"""Build the complete walkthrough and original-point figures for representative cases."""
import argparse
import csv
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

from detect import suppress_texture
from native import evidence
from preprocess import save_json


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def data(folder, name):
    return np.load(folder / f"{name}.npy", mmap_mode="r")


def draw_box(axis, box, color, lw=1.4):
    x, y, x1, y1 = box
    axis.add_patch(Rectangle((x, y), x1-x, y1-y, fill=False, edgecolor=color, linewidth=lw))


def raw_view(local, cache, case, coords, codes, height, bounds, raw_box):
    x0, y0, x1, y1 = bounds
    y_axis = data(cache, "raw_scan_coordinate")
    center = int((raw_box[1]+raw_box[3])//2)
    center_local = int(np.clip(center-y0, 0, len(coords)-1))
    fig, ax = plt.subplots(1, 3, figsize=(11.7, 3.65), layout="constrained")
    im = ax[0].imshow(np.ma.masked_invalid(height), cmap="coolwarm", vmin=-.7, vmax=.7,
                      extent=(x0, x1, y1, y0), interpolation="nearest", aspect="auto")
    ax[0].set_facecolor("#44484d")
    draw_box(ax[0], raw_box, "#151515")
    ax[0].set_title("Original-point radial residual")
    ax[0].set_xlabel("Raw point column")
    ax[0].set_ylabel("Raw scan row")
    fig.colorbar(im, ax=ax[0], shrink=.75, label="inward mm")
    zz = coords[center_local]
    keep = codes[center_local] == 0
    xx = np.arange(x0,x1)
    ax[1].plot(xx, height[center_local], color="#245486", lw=1.1)
    ax[1].axvspan(raw_box[0], raw_box[2], color="#e0a832", alpha=.18)
    ax[1].axhline(0, color=".6", lw=.7)
    ax[1].set_title(f"Raw row {center}")
    ax[1].set_xlabel("Raw point column")
    ax[1].set_ylabel("Inward residual (mm)")
    ax[1].grid(alpha=.15)
    sample_y = np.arange(len(coords))[::2]
    sample_x = np.arange(coords.shape[1])[::2]
    sampled = np.ix_(sample_y, sample_x)
    pts = coords[sampled]
    code = codes[sampled]
    z = height[sampled]
    observed = (code == 0) & np.isfinite(z)
    scan = np.broadcast_to(y_axis[y0:y1][::2,None]-y_axis[y0], code.shape)
    ax[2].scatter(pts[..., 0][observed], scan[observed], c=z[observed], s=2,
                  cmap="coolwarm", vmin=-.7, vmax=.7)
    ax[2].set_title("Original X and scan positions")
    ax[2].set_xlabel("X (mm)")
    ax[2].set_ylabel("Scan position offset")
    fig.savefig(local / f"{case}.png", dpi=190)
    plt.close(fig)
    rr, cc = np.indices(codes.shape)
    values = np.column_stack(((rr+y0).ravel(), (cc+x0).ravel(), coords[...,0].ravel(),
                              np.broadcast_to(y_axis[y0:y1,None], codes.shape).ravel(),
                              coords[...,1].ravel(), codes.ravel(), height.ravel()))
    np.savetxt(local / f"{case}_points.csv", values, delimiter=",",
               fmt=["%d","%d","%.7f","%.7f","%.7f","%d","%.7f"], comments="",
               header="raw_row,raw_col,X_mm,scan_position,Z_mm,raw_status,inward_residual_mm")


def make_cases(cache, out, demo, test_samples):
    case_dir = out / "案例"
    case_dir.mkdir(exist_ok=True)
    definitions = []
    for sample in [demo, *test_samples]:
        ev = read_json(out/sample/"evidence.json")
        cand = read_table(out/sample/"candidates.csv")
        if ev["matched"] and len(definitions) == 0:
            c = cand[int(next(iter(ev["matched"])))-1]
            definitions.append(("01_match", sample, c, None))
    for sample in test_samples:
        ev = read_json(out/sample/"evidence.json")
        if ev["missed"]:
            definitions.append(("02_missed", sample, None, ev["annotations"][ev["missed"][0]-1]))
            break
    unmatched = []
    for sample in test_samples:
        cand = read_table(out/sample/"candidates.csv")
        unmatched.extend((float(c["score"]), sample, c) for c in cand if not c["label_match"])
    if unmatched:
        _, sample, c = max(unmatched, key=lambda p: p[0])
        definitions.append(("03_unmatched", sample, c, None))
    if not any(case == "02_missed" for case, *_ in definitions):
        for sample in test_samples:
            cand = read_table(out/sample/"candidates.csv")
            bad = next((c for c in cand if c["label_match"] and c["category"] != "bubble"), None)
            if bad:
                definitions.append(("02_category_review", sample, bad, None))
                break
    debris_cases = [(float(c["raw_missing_fraction"]), s, c)
                    for s in test_samples for c in read_table(out/s/"candidates.csv")
                    if c["category"] == "debris"]
    if debris_cases:
        _, sample, c = max(debris_cases, key=lambda item: item[0])
        definitions.append(("04_suspected_debris", sample, c, None))
    cases = []
    for case, sample, candidate, ann in definitions:
        folder = cache / sample
        meta = read_json(folder/"meta.json")
        raw_box = (ann["raw_box"] if ann else
                   [int(candidate[f"raw_{part}"]) for part in ("col0","row0","col1","row1")])
        raw, height, coords, codes, bounds = evidence(data(folder, "raw_xz"),
                                                        data(folder, "raw_status"), meta, raw_box)
        raw_view(case_dir, folder, case, coords, codes, height, bounds, raw_box)
        cases.append(dict(case=case, sample=sample, raw_box=raw_box, native=raw,
                          candidate=candidate, annotation=ann))
    save_json(case_dir / "cases.json", cases)


def walkthrough(cache, out, frozen):
    config = frozen["config"]
    demo = config["demo"]
    folder, result = cache/demo, out/demo
    ev = read_json(result/"evidence.json")
    names = ("radial observed_radius grid_status repaired raw_status source_row source_col "
             "left_col right_col raw_to_grid theta arc scan_coord height").split()
    np.savez_compressed(result/"geometry.npz", **{name: data(folder, name) for name in names})
    shutil.copyfile(folder/"meta.json", result/"geometry_meta.json")
    shutil.copyfile(folder/"height_preview.png", result/"height_preview.png")
    height = data(folder, "height")
    annotation = ev["annotations"][0]
    raw_box = annotation["raw_box"]
    rr, cc = np.ix_(np.arange(raw_box[1]-30,raw_box[3]+30),
                    np.arange(raw_box[0]-25,raw_box[2]+25))
    coords = data(folder,"raw_xz")[rr, cc]
    raw_codes = data(folder,"raw_status")[rr, cc]
    score = data(result,"score")
    h, w = score.shape
    x0,y0,x1,y1 = annotation["box"]
    patch = np.s_[y0-26:y1+26, x0-26:x1+26]
    bounds = (x0-26,x1+26,y1+26,y0-26)
    signed = height[patch]
    clean, _ = suppress_texture(height, config["reference_rows"][demo][0])
    fig, ax = plt.subplots(2, 3, figsize=(12, 7.2), layout="constrained")
    X, Z, ok = coords[...,0], coords[...,1], raw_codes == 0
    ys = np.broadcast_to(rr, X.shape)
    ax[0,0].scatter(X[ok][::4], ys[ok][::4], c=Z[ok][::4], s=2, cmap="viridis")
    ax[0,0].set_title("1  Original Cartesian points")
    ax[0,0].set_xlabel("X (mm) · color: Z")
    ax[0,0].set_ylabel("Scan row")
    ax[0,0].invert_yaxis()
    ax[0,1].imshow(signed, vmin=-.45, vmax=.45, cmap="coolwarm", extent=bounds)
    ax[0,1].set_title("2  Inward height in mm")
    ax[0,2].imshow(clean[patch], vmin=-.32, vmax=.32, cmap="coolwarm", extent=bounds)
    ax[0,2].set_title("3  Directional texture suppressed")
    sample_strip = max(0, min(14, (x0-48)//128))
    ref = config["reference_rows"][demo][0]
    col = sample_strip*128
    ax[1,0].imshow(clean[ref:ref+256,col:col+256], cmap="coolwarm", vmin=-.32, vmax=.32)
    ax[1,0].set_title(f"4  Reference tile  ({ref}, {col})")
    peak = max(1., frozen["selected"]["threshold"]*2)
    ax[1,1].imshow(score[patch], cmap="magma", vmin=0, vmax=peak, extent=bounds)
    draw_box(ax[1,1], annotation["box"], "#52eaff")
    for c in read_table(result/"candidates.csv"):
        if c["label_match"]:
            draw_box(ax[1,1], [int(c[label]) for label in ("x0","y0","x1","y1")], "#70f6be")
    ax[1,1].set_title("5  Fused score and location")
    ax[1,2].imshow(Image.open(result/"locations.png"))
    ax[1,2].axis("off")
    ax[1,2].set_title("6  Whole-tire overview")
    fig.savefig(result/"walkthrough.png", dpi=185)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    frozen = read_json(a.out/"frozen.json")
    config = frozen["config"]
    walkthrough(a.cache, a.out, frozen)
    make_cases(a.cache, a.out, config["demo"], config["test"])
