"""Choose the configuration on validation tires, then evaluate frozen settings."""
import argparse
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw

from detect import MODES, TILE, components, detect, load_sample, screen_recurrent_artifacts, write_csv
from native import evidence, verify_category
from preprocess import save_json


def map_annotations(archive, sample, folder):
    annotation = json.loads(subprocess.check_output(
        ["tar", "-xOf", str(archive), f"{sample}*/0/0.json"]))
    rows = np.load(folder / "source_row.npy")
    points_to_col = np.load(folder / "raw_to_grid.npy", mmap_mode="r")
    ih, iw = annotation["imageHeight"], annotation["imageWidth"]
    h, w = points_to_col.shape
    result = []
    for item in annotation["shapes"]:
        polygon = np.asarray(item["points"], dtype=float)
        raw = polygon*np.array([(w-1)/(iw-1), (h-1)/(ih-1)])
        left, top = np.floor(raw.min(axis=0)).astype(int)
        right, bottom = np.ceil(raw.max(axis=0)).astype(int)+1
        # Map the full raw reference envelope to account for curved raw columns.
        obs = (rows >= top) & (rows < bottom)
        block = points_to_col[rows[obs], left:right]
        cols = block[block >= 0]
        ys = np.flatnonzero(obs)
        box = [int(cols.min()), int(ys[0]), int(cols.max()+1), int(ys[-1]+1)] if cols.size else None
        result.append(dict(code=item["label"], box=box, raw_box=list(map(int, (left,top,right,bottom))),
                           category="bubble" if item["label"] == "122" else "unverified"))
    return result


def iou(a, b):
    dx = max(0, min(a[2], b[2])-max(a[0], b[0]))
    dy = max(0, min(a[3], b[3])-max(a[1], b[1]))
    a_area = (a[2]-a[0])*(a[3]-a[1])
    b_area = (b[2]-b[0])*(b[3]-b[1])
    return dx*dy / (a_area+b_area-dx*dy)


def assess(candidates, annotations, score, overlap):
    allowed, excluded = [], []
    for j, gt in enumerate(annotations):
        b = gt["box"]
        testable = (b is not None and np.isfinite(score[b[1]:b[3], b[0]:b[2]]).mean() >= .5)
        (allowed if testable else excluded).append(j)
    match, used = {}, set()
    for i, cand in enumerate(candidates):
        available = [(iou(cand["box"], annotations[j]["box"]), j) for j in allowed if j not in used]
        if not available:
            continue
        value, j = max(available)
        if value >= overlap:
            match[i] = (j, value)
            used.add(j)
    return match, [j for j in allowed if j not in used], excluded


def metrics(tp, fp, fn):
    return dict(tp=tp, unmatched=fp, fn=fn,
                precision=tp/max(tp+fp, 1), recall=tp/max(tp+fn, 1),
                f1=2*tp/max(2*tp+fp+fn, 1))


def validation(args, config):
    comparisons = [*MODES, "2shot_screened", "1shot_screened"]
    totals = {(mode, th): [0, 0, 0, 0] for mode in comparisons for th in config["thresholds"]}
    for sample in config["validation"]:
        folder = args.cache / sample
        ref_row = config["reference_rows"][sample][0]
        feat, valid, height, status, repaired, *_ = load_sample(folder, ref_row)
        for mode in MODES:
            if mode == "2shot_no_texture":
                del feat
                feat, valid, height, status, repaired, *_ = load_sample(folder, ref_row, False)
            fused, _, _ = detect(feat, valid, config["reference_rows"][sample], mode, sample)
            # Annotation is accessed by evaluation only, after constructing the scores.
            truth = map_annotations(args.archive, sample, folder)
            for threshold in config["thresholds"]:
                compare_screen = mode in ("1shot", "2shot")
                diagnostics = (feat, height, status, repaired) if compare_screen else None
                candidates = components(fused, threshold, diagnostics)
                cases = [(mode, candidates)]
                if compare_screen:
                    cases.append((f"{mode}_screened", screen_recurrent_artifacts(candidates, fused.shape)))
                for variant, rows in cases:
                    match, fn, excluded = assess(rows, truth, fused, config["match_iou"])
                    total = totals[(variant, threshold)]
                    total[0] += len(match)
                    total[1] += len(rows)-len(match)
                    total[2] += len(fn)
                    total[3] += len(excluded)
            choices = [(th, *totals[mode,th][:3]) for th in config["thresholds"]]
            print("validation", sample, mode, choices, flush=True)
        del feat, valid, fused
    rows = [dict(mode=mode, threshold=th, **metrics(tp, fp, fn), unscored=excluded)
            for (mode, th), (tp, fp, fn, excluded) in totals.items()]
    write_csv(args.out / "validation_grid.csv", rows)
    rank = lambda x: (x["f1"], x["recall"], x["precision"], -MODES[x["mode"].removesuffix("_screened")][0],
                      not MODES[x["mode"].removesuffix("_screened")][1], x["threshold"])
    best_by_mode = [max((r for r in rows if r["mode"] == mode), key=rank) for mode in comparisons]
    selected = max(best_by_mode, key=rank)
    save_json(args.out / "frozen.json", dict(selected=selected, best_by_mode=best_by_mode,
                                           match_iou=config["match_iou"], config=config))
    print("FROZEN", selected, flush=True)


def save_preview(path, score, annotations, candidates, match, threshold):
    # Row/column aspect is compressed for the overview. Numeric maps preserve full grid.
    s = np.clip(np.nan_to_num(score)/max(2*threshold, 1), 0, 1)
    rgb = np.stack([np.minimum(s*2.3, 1), np.clip(s*2-0.5, 0, 1),
                    .13 + .26*(1-s)], axis=-1)
    rgb[~np.isfinite(score)] = (.24, .26, .29)
    h, w = score.shape
    img = Image.fromarray(np.round(255*rgb).astype(np.uint8)).resize((700, 1300), Image.Resampling.BILINEAR)
    img.save(path / "heatmap.png")
    handle = ImageDraw.Draw(img)
    to_image = lambda b: tuple(round(v*(700/w if i % 2 == 0 else 1300/h)) for i, v in enumerate(b))
    for i, candidate in enumerate(candidates):
        handle.rectangle(to_image(candidate["box"]), outline="#66edba" if i in match else "#f2c16a", width=2)
    for annotation in annotations:
        if annotation["box"] is not None:
            handle.rectangle(to_image(annotation["box"]), outline="#63d8ff", width=1)
    img.save(path / "locations.png")


def write_candidates(path, candidates, match, source_row, left, right, coords, status, meta):
    records = []
    for i, cand in enumerate(candidates):
        x0, y0, x1, y1 = cand["box"]
        raw = np.concatenate((left[y0:y1,x0:x1].ravel(), right[y0:y1,x0:x1].ravel()))
        raw = raw[raw >= 0]
        raw_box = [int(raw.min()), int(source_row[y0]), int(raw.max())+1, int(source_row[y1-1])+1]
        cand["raw_box"] = raw_box
        raw_features, *_ = evidence(coords, status, meta, raw_box)
        cand["category"] = verify_category(cand["category"], raw_features)
        records.append(dict(candidate=i+1, x0=x0, y0=y0, x1=x1, y1=y1,
                            raw_row0=raw_box[1], raw_row1=raw_box[3],
                            raw_col0=raw_box[0], raw_col1=raw_box[2],
                            area=cand["area"], score=cand["score"], category=cand["category"],
                            height_mm=cand["height_mm"], positive_fraction=cand["positive_fraction"],
                            valid_fraction=cand["valid_fraction"], missing_fraction=cand["missing_fraction"],
                            repair_fraction=cand["repair_fraction"], persistence=cand["persistence"],
                            roughness_ratio=cand["roughness_ratio"], **raw_features,
                            label_match=match[i][0]+1 if i in match else "",
                            box_iou=round(match[i][1], 5) if i in match else ""))
    keys = ("candidate x0 y0 x1 y1 raw_row0 raw_row1 raw_col0 raw_col1 area score category height_mm "
            "positive_fraction valid_fraction missing_fraction repair_fraction persistence roughness_ratio "
            "raw_valid_fraction raw_missing_fraction raw_h90_mm raw_jump99_mm "
            "label_match box_iou").split()
    write_csv(path / "candidates.csv", records, keys)


def final_evaluation(args, config):
    frozen = json.loads((args.out / "frozen.json").read_text(encoding="utf-8"))
    if frozen["config"] != config:
        raise ValueError("experiment config changed after validation")
    mode, threshold = (frozen["selected"][key] for key in ("mode", "threshold"))
    scoring_mode = mode.removesuffix("_screened")
    summaries = []
    for split in ("validation", "test"):
        for sample in config[split]:
            folder = args.cache / sample
            started = time.perf_counter()
            out = args.out / sample
            out.mkdir(parents=True, exist_ok=True)
            feat, valid, height, status, repaired, feature_sec, slopes = load_sample(
                folder, config["reference_rows"][sample][0], mode != "2shot_no_texture")
            demo = sample == config["demo"]
            score, refs, tiles = detect(feat, valid, config["reference_rows"][sample], scoring_mode, sample,
                                        out if demo else None)
            scored_time = time.perf_counter()-started
            if not demo:
                write_csv(out / "tiles.csv", tiles)
                write_csv(out / "references.csv", refs)
            candidates = components(score, threshold, (feat, height, status, repaired))
            if mode.endswith("_screened"):
                candidates = screen_recurrent_artifacts(candidates, score.shape)
            inference_sec = time.perf_counter()-started
            truth = map_annotations(args.archive, sample, folder)
            match, missed, excluded = assess(candidates, truth, score, config["match_iou"])
            read = lambda name: np.load(folder / f"{name}.npy", mmap_mode="r")
            for annotation in truth:
                a, b = annotation["raw_box"][1::2]
                for ref_row in config["reference_rows"][sample]:
                    native = read("source_row")[ref_row:ref_row+TILE]
                    if np.any((native >= a) & (native < b)):
                        raise ValueError(f"{sample} known bubble overlaps a reference row")
            meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
            write_candidates(out, candidates, match, read("source_row"), read("left_col"),
                             read("right_col"), read("raw_xz"), read("raw_status"), meta)
            save_preview(out, score, truth, candidates, match, threshold)
            matched_cls = [candidates[i]["category"] for i in match]
            summary = dict(sample=sample, split=split, mode=mode, threshold=threshold,
                           grid_h=valid.shape[0], grid_w=valid.shape[1], coverage=round(float(np.isfinite(score).mean()), 5),
                           label_count=len(truth), **metrics(len(match), len(candidates)-len(match), len(missed)),
                           unscored=len(excluded), classified_bubble=matched_cls.count("bubble"),
                           classified_debris=matched_cls.count("debris"), classified_review=matched_cls.count("review"),
                           all_bubble=sum(c["category"]=="bubble" for c in candidates),
                           all_debris=sum(c["category"]=="debris" for c in candidates),
                           all_review=sum(c["category"]=="review" for c in candidates),
                           preprocess_seconds=meta["preprocess_seconds"], feature_seconds=round(feature_sec, 2),
                           score_seconds=round(scored_time-feature_sec, 2),
                           inference_seconds=round(inference_sec, 2))
            summaries.append(summary)
            save_json(out / "evidence.json", dict(annotations=truth, groove_slopes=slopes,
                      matched={i+1: [j+1, v] for i,(j,v) in match.items()},
                      missed=[j+1 for j in missed], unscored=[j+1 for j in excluded], summary=summary))
            print(summary, flush=True)
            del feat, valid, score
    write_csv(args.out / "per_tire.csv", summaries)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("validation", "test", "all"))
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    if a.phase in ("validation", "all"):
        validation(a, cfg)
    if a.phase in ("test", "all"):
        final_evaluation(a, cfg)
