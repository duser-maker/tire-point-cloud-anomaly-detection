"""Few-shot geometric subspace detection and overlap reconstruction."""
import csv
import time

import numpy as np
from scipy import ndimage as ndi

from preprocess import normalized_blur


TILE = 256
STRIDE = 128
GUARD = 192
MODES = {"1shot": (1, False), "2shot": (2, False), "2shot_missing": (2, True),
         "2shot_no_texture": (2, False)}


def write_csv(path, rows, fieldnames=None):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def positions(length):
    if length < TILE:
        raise ValueError("dimension smaller than tile")
    return sorted(set(range(0, length-TILE+1, STRIDE)) | {length-TILE})


def features(height, missing):
    valid = np.isfinite(height)
    small = normalized_blur(height, valid, (3., 1.5))
    medium = normalized_blur(height, valid, (8., 4.))
    large = normalized_blur(height, valid, (16., 8.))
    rough = np.sqrt(normalized_blur((height-small)**2, valid, (3., 1.5)))
    gradient = np.hypot(ndi.sobel(small, axis=0)/8, ndi.sobel(small, axis=1)/16)
    miss = ndi.gaussian_filter(missing.astype(np.float32), (4., 2.))
    return np.stack((small, medium, large, rough, gradient, miss), axis=-1), valid


def suppress_texture(height, row):
    """Remove persistent diagonal grooves by smoothing along their estimated direction."""
    valid = np.isfinite(height)
    filled = np.nan_to_num(height, nan=0.)
    h, w = height.shape
    accum = np.zeros_like(filled)
    weights = np.zeros(w, np.float32)
    slopes = []
    for start in range(0, w, 256):
        stop = min(start+256, w)
        a, b = max(0, start-100), min(w, stop+100)
        chunk = filled[:, a:b]
        ref = chunk[row+28:row+TILE-28]
        # Use the shorter shift to resolve the slope without a full groove-period alias.
        dx = 24
        slope_i = min(range(5, 17), key=lambda dy: np.mean(
            (ref[20:-20, :-dx]-ref[20+dy:len(ref)-20+dy, dx:])**2))
        slope = slope_i/dx
        slopes.append(slope)
        origin = (b-a-1)*.5
        forward = np.array([[1., slope], [0., 1.]])
        reverse = np.array([[1., -slope], [0., 1.]])

        def along(array):
            flat = ndi.affine_transform(array, forward, offset=(-slope*origin, 0.),
                                        order=1, mode="nearest")
            flat = ndi.gaussian_filter1d(flat, 39., axis=1, mode="nearest", truncate=2.5)
            return ndi.affine_transform(flat, reverse, offset=(slope*origin, 0.),
                                        order=1, mode="nearest")

        average = along(chunk)/np.maximum(along(valid[:, a:b].astype(np.float32)), .02)
        weight = np.ones(b-a, np.float32)
        if start > a:
            weight[:start-a] = np.linspace(0, 1, start-a, endpoint=False)
        if b > stop:
            weight[stop-a:] = np.linspace(1, 0, b-stop, endpoint=False)
        accum[:, a:b] += average*weight
        weights[a:b] += weight
    return height-accum/weights, slopes


def subspace(reference):
    center = np.median(reference, axis=0)
    floors = np.array([.015, .012, .009, .005, .003, .018][:len(center)], np.float32)
    scale = np.maximum(1.4826*np.median(np.abs(reference-center), axis=0), floors)
    z = (reference-center)/scale
    keep = np.max(np.abs(z), axis=1) <= 5.5
    trimmed = z[keep] if keep.sum() >= 128 else np.clip(z, -5.5, 5.5)
    offset = trimmed.mean(axis=0)
    covariance = np.cov(trimmed, rowvar=False)
    eigen, basis = np.linalg.eigh(covariance)
    # Soft weighting lets the score respond to a large departure along a normal mode.
    weights = (1/np.sqrt(np.maximum(eigen, .5))).astype(np.float32)
    weights[:-2] = np.maximum(weights[:-2], 1)
    weights[-2:] *= .55
    transform = basis.astype(np.float32)*weights

    def residual(values):
        shifted = (values-center)/scale-offset
        proj = shifted @ transform
        geometric = np.sqrt(np.sum(proj*proj, axis=-1)/len(scale))
        return .75*geometric + .25*np.maximum(shifted[..., 1], 0)

    raw = residual(trimmed*scale+center)
    midpoint = np.median(raw)
    spread = max(.225, float(1.4826*np.median(np.abs(raw-midpoint))))

    def score(values):
        return np.maximum(0, (residual(values)-midpoint)/spread)

    return score


def detect(feat, valid, reference_rows, mode, sample, out=None):
    k, include_missing = MODES[mode]
    cols, rows = positions(valid.shape[1]), positions(valid.shape[0])
    if (len(reference_rows) < max(s[0] for s in MODES.values())
            or any(r not in rows for r in reference_rows)
            or min(np.diff(sorted(reference_rows))) < TILE):
        raise ValueError(f"{sample}: invalid reference row list {reference_rows}")
    score_sum = np.zeros(valid.shape, np.float32)
    weight_sum = np.zeros_like(score_sum)
    axis = np.maximum(.05, np.hanning(TILE)).astype(np.float32)
    weight = axis[:, None]*axis[None, :]
    records, refs = [], []
    tile_heat = {}
    for strip, col in enumerate(cols):
        samples = []
        for shot, row in enumerate(reference_rows[:k], 1):
            cut = np.s_[row:row+TILE, col:col+TILE]
            ref_valid = valid[cut]
            channel_cut = feat[cut][..., :6 if include_missing else 5]
            samples.append(channel_cut[::3, ::3][ref_valid[::3, ::3]])
            refs.append(dict(sample=sample, strip=strip, shot=shot, row=row, col=col,
                             height=TILE, width=TILE, valid_fraction=round(float(ref_valid.mean()), 5)))
        ref = np.concatenate(samples, axis=0)
        if len(ref) < 256:
            raise ValueError(f"{sample}: strip {strip} has insufficient normal reference")
        scoring = subspace(ref)
        for row in rows:
            cut = np.s_[row:row+TILE, col:col+TILE]
            ref_valid = valid[cut]
            shared = any(row < rr+TILE and row+TILE > rr for rr in reference_rows)
            halo = any(row < rr+TILE+GUARD and row+TILE > rr-GUARD for rr in reference_rows)
            own = row in reference_rows[:k]
            split = ("reference" if own else "overlap_excluded" if shared else
                     "guard_excluded" if halo else "query")
            tile_id = f"s{strip:02d}_r{row:04d}"
            record = dict(sample=sample, tile=tile_id, strip=strip, row=row, col=col,
                          height=TILE, width=TILE, valid_fraction=round(float(ref_valid.mean()), 5),
                          role=split, score_p99="")
            if split == "query" and ref_valid.any():
                values = feat[cut][..., :6 if include_missing else 5]
                score = scoring(values).reshape(TILE, TILE)
                score[~ref_valid] = 0
                score_sum[cut] += score*weight
                weight_sum[cut] += ref_valid*weight
                if out is not None:
                    record["score_p99"] = round(float(np.percentile(score[ref_valid], 99)), 5)
                    tile_heat[tile_id] = np.round(np.minimum(score, 63.75)*4).astype(np.uint8)
            records.append(record)
    covered = weight_sum > 0
    fused = score_sum / np.maximum(weight_sum, 1e-7)
    fused = normalized_blur(fused, covered, (2.6, 1.35))
    fused[~covered] = np.nan
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        write_csv(out / "tiles.csv", records)
        write_csv(out / "references.csv", refs)
        np.savez_compressed(out / "tile_heatmaps.npz", **tile_heat)
        np.save(out / "score.npy", fused)
    return fused, refs, records


def components(fused, threshold, diagnostics=None):
    active = np.nan_to_num(fused) >= threshold
    # Join very small breaks only. Use 8-neighbour connectivity across all tile edges.
    active = ndi.binary_closing(active, structure=np.ones((5, 3), bool)) & np.isfinite(fused)
    labels, count = ndi.label(active, structure=np.ones((3, 3)))
    candidates = []
    for i, region in enumerate(ndi.find_objects(labels, count), 1):
        if not region:
            continue
        ry, rx = region
        dy, dx = ry.stop-ry.start, rx.stop-rx.start
        if dy < 10 or dx < 5 or dy/dx > 12 or dx/dy > 5 or dy > 280 or dx > 160:
            continue
        own = labels[region] == i
        area = int(own.sum())
        if area < 62 or area < .17*dy*dx:
            continue
        scores = fused[region][own]
        peak = float(scores.max())
        result = dict(box=[rx.start, ry.start, rx.stop, ry.stop], area=area, score=round(peak, 4))
        if diagnostics is not None:
            feat, height, status, repaired = diagnostics
            h1, h2 = feat[region][..., 0][own], feat[region][..., 1][own]
            roi_h, roi_code = height[region], status[region]
            miss = float((roi_code == 2).mean())
            fill = float(repaired[region].mean())
            positive = float(np.mean(h2 > .035))
            continuity = float(np.isfinite(roi_h).mean())
            high = float(np.percentile(h2, 90))
            peak1 = float(np.percentile(np.abs(h1), 95))
            rough = float(np.percentile(feat[region][..., 3][own], 90))
            persistent = high/max(peak1, .02)
            sharp_ratio = rough/max(peak1, .02)
            if positive >= .64 and high >= .065 and continuity >= .92 and persistent >= .48 and sharp_ratio < .30:
                category = "bubble"
            elif (miss >= .035 and sharp_ratio >= .26 and peak1 >= .14
                  and persistent < .42):
                category = "debris"
            else:
                category = "review"
            result.update(category=category, height_mm=round(high, 5),
                          positive_fraction=round(positive, 5), valid_fraction=round(continuity, 5),
                          missing_fraction=round(miss, 5), repair_fraction=round(fill, 5),
                          persistence=round(persistent, 5), roughness_ratio=round(sharp_ratio, 5))
        candidates.append(result)
    return sorted(candidates, key=lambda c: (-c["score"], c["box"]))


def screen_recurrent_artifacts(candidates, shape):
    """Reject recurring narrow scanner-column responses and unsupported edge responses."""
    h, w = shape
    stripe_groups = [set() for _ in range((w+15)//16)]
    for c in candidates:
        x0, y0, x1, y1 = c["box"]
        if c["missing_fraction"] >= .012 or (y1-y0) >= 2.8*(x1-x0):
            stripe_groups[(x0+x1)//32].add((y0+y1)//512)
    filtered = []
    for c in candidates:
        x0, y0, x1, y1 = c["box"]
        stripe_id = (x0+x1)//32
        occurrences = set.union(*stripe_groups[max(0,stripe_id-1):stripe_id+2])
        recurrent = len(occurrences) >= 4 and (
            c["missing_fraction"] >= .014 or (y1-y0) >= 2.6*(x1-x0))
        at_edge = min(x0, y0, w-x1, h-y1) <= 3
        unreliable_edge = at_edge and (c["missing_fraction"] >= .025 or c["positive_fraction"] < .6)
        low_support = c["height_mm"] < .044 and c["roughness_ratio"] < .30
        if not (recurrent or unreliable_edge or low_support):
            filtered.append(c)
    return filtered


def load_sample(folder, reference_row, texture=True):
    t = time.perf_counter()
    read = lambda name: np.load(folder / f"{name}.npy", mmap_mode="r")
    height, status, repaired = read("height"), read("grid_status"), read("repaired")
    slopes = []
    if texture:
        height, slopes = suppress_texture(height, reference_row)
    feat, valid = features(height, status == 2)
    return feat, valid, height, status, repaired, time.perf_counter()-t, slopes
