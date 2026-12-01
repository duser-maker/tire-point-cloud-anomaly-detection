"""Convert each raw Cartesian tire scan to a common angular grid."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import time

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from circle import fit_scan_circle


def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def sample_ids(archive):
    listing = subprocess.check_output(["tar", "-tf", str(archive)])
    return sorted({m.decode("ascii") for m in re.findall(
        rb"(?m)^([A-Z0-9]{10})[^\r\n]*/0/0\.csv\r?$", listing)})


def read_csv(archive, sample, folder):
    # Read bytes directly; avoid a second pass through a >1 GB text member.
    raw = folder / "raw_xz.npy"
    y_path = folder / "raw_scan_coordinate.npy"
    if raw.exists() and y_path.exists():
        return np.load(raw, mmap_mode="r"), np.load(y_path)
    listing = subprocess.check_output(["tar", "-tvf", str(archive)])
    entry = next(line for line in listing.splitlines()
                 if sample.encode() in line and line.endswith(b"/0/0.csv"))
    byte_size = int(entry.split()[4])
    # Resizable disk-backed intermediate with a conservative starting allowance.
    start = time.perf_counter()
    block_size = 128
    temp = folder / "raw_xz.partial"
    ys = []
    with subprocess.Popen(["tar", "-xOf", str(archive), f"{sample}*/0/0.csv"],
                          stdout=subprocess.PIPE, bufsize=2**21) as proc:
        header = proc.stdout.readline().decode("utf-8-sig").strip().split(",")
        count = 2 * ((len(header) - 3) // 2)
        if header[:5] != ["index", "encoder", "M", "X0", "Y0"] or count != 12000:
            raise ValueError(f"{sample}: unrecognized header")
        rows = np.empty((block_size, count), dtype=np.float32)
        with temp.open("wb") as dst:
            for line in proc.stdout:
                # Keep empty fields as NaN; do not silently accept short rows.
                if b",," in line or line.rstrip().endswith(b","):
                    line = line.replace(b",,", b",nan,").replace(b",,", b",nan,")
                    if line.rstrip().endswith(b","):
                        line = line.rstrip() + b"nan"
                values = np.fromstring(line, dtype=np.float64, sep=",")
                if values.size != count + 3:
                    raise ValueError(f"{sample}: invalid scan line {len(ys)}")
                rows[len(ys) % block_size] = values[3:]
                ys.append(values[2])
                if len(ys) % block_size == 0:
                    rows.tofile(dst)
            rows[:len(ys) % block_size].tofile(dst)
        if proc.wait():
            raise RuntimeError(f"tar could not extract {sample}")
    if len(ys) < 2:
        raise ValueError(f"{sample}: empty point cloud")
    mem = np.memmap(temp, mode="r", dtype=np.float32, shape=(len(ys), 6000, 2))
    np.save(raw, mem)
    del mem
    temp.unlink()
    np.save(y_path, ys)
    print(f"{sample}: parsed {len(ys)} lines / {byte_size:,} bytes in {time.perf_counter()-start:.1f}s", flush=True)
    return np.load(raw, mmap_mode="r"), np.asarray(ys)


def flatten(coords, y, width):
    x, z = coords[..., 0], coords[..., 1]
    present = np.isfinite(x) & np.isfinite(z) & ~((x == 0) & (z == 0))
    valid = present & (x <= 100) & np.isfinite(y[:, None])
    dead_inferred = ~present.any(axis=0)
    # Raw codes: 0 observed; 1 geometric exclusion; 2 raw missing;
    # 3 consistently unobserved scanner columns; 4 missing scan coordinate.
    raw_status = np.full(x.shape, 2, np.uint8)
    raw_status[:, dead_inferred] = 3
    raw_status[present] = 1
    raw_status[valid] = 0
    raw_status[~np.isfinite(y)] = 4
    fit_rows = np.linspace(0, len(y)-1, min(1200, len(y))).astype(int)
    cx, cz, radius, stats = fit_scan_circle(coords[fit_rows], valid[fit_rows])
    count = valid.sum(axis=1)
    middle = np.median(count[count > 0])
    rows = np.flatnonzero((count >= .5*middle) & (count <= 3*middle))

    def profile(r):
        ids = np.flatnonzero(valid[r])
        dx, dz = x[r, ids].astype(float)-cx, z[r, ids].astype(float)-cz
        return ids, np.unwrap(np.arctan2(dz, dx)), np.hypot(dx, dz)

    edges = np.array([np.percentile(profile(r)[1], (2, 50, 98)) for r in rows])
    center = np.median(edges[:, 1])
    shifts = 2*np.pi*np.rint((center-edges[:, 1])/(2*np.pi))
    lo, hi = np.median(edges[:, (0, 2)] + shifts[:, None], axis=0)
    theta = np.linspace(lo, hi, width)
    step = theta[1]-theta[0]
    shape = (len(rows), width)
    radius_grid = np.full(shape, np.nan, np.float32)
    observed_grid = radius_grid.copy()
    source_col = np.full(shape, -1, np.int16)
    left_col = source_col.copy()
    right_col = source_col.copy()
    grid_status = np.ones(shape, np.uint8)
    raw_to_grid = np.full(x.shape, -1, np.int16)
    for out, (r, shift) in enumerate(zip(rows, shifts)):
        ids, angles, rr = profile(r)
        angles += shift
        bins = np.rint((angles-lo)/step).astype(int)
        in_grid = (bins >= 0) & (bins < width)
        raw_to_grid[r, ids[in_grid]] = bins[in_grid]
        source_axis = np.arange(ids[0], ids[-1]+1)
        missing_ids = source_axis[raw_status[r, source_axis] == 2]
        missing_bins = np.rint((np.interp(missing_ids, ids, angles)-lo)/step).astype(int)
        missing_inside = (missing_bins >= 0) & (missing_bins < width)
        raw_to_grid[r, missing_ids[missing_inside]] = missing_bins[missing_inside]

        order = np.argsort(angles, kind="stable")
        angles, first = np.unique(angles[order], return_index=True)
        ids, rr = ids[order[first]], rr[order[first]]
        if len(angles) < 2:
            continue
        inside = np.flatnonzero((theta >= angles[0]) & (theta <= angles[-1]))
        right = np.searchsorted(angles, theta[inside]).clip(1, len(angles)-1)
        left = right-1
        left_col[out, inside], right_col[out, inside] = ids[left], ids[right]
        nearest = np.where(theta[inside]-angles[left] <= angles[right]-theta[inside], left, right)
        source_col[out, inside] = ids[nearest]
        radius_grid[out, inside] = np.interp(theta[inside], angles, rr)
        # Count the original raw states between the two angular contributors.
        a, b = np.minimum(ids[left], ids[right]), np.maximum(ids[left], ids[right])
        missing = np.r_[0, np.cumsum(raw_status[r] == 2)]
        excluded = np.r_[0, np.cumsum(raw_status[r] == 1)]
        dead = np.r_[0, np.cumsum(raw_status[r] == 3)]
        code = np.select([dead[b+1] > dead[a], excluded[b+1] > excluded[a],
                          missing[b+1] > missing[a]], [3, 1, 2], default=0)
        grid_status[out, inside] = code
        trusted = inside[code == 0]
        observed_grid[out, trusted] = radius_grid[out, trusted]

    # Only interpolate restricted gaps; preserve the untouched masks and measurements.
    fill = np.isfinite(radius_grid) & (grid_status == 2) & (np.abs(left_col-right_col) <= 16)
    radial = np.where(fill, radius_grid, observed_grid).astype(np.float32)
    maps = dict(radial=radial, observed_radius=observed_grid, grid_status=grid_status,
                repaired=fill, raw_status=raw_status, source_col=source_col,
                left_col=left_col, right_col=right_col, raw_to_grid=raw_to_grid,
                source_row=rows, theta=theta, arc=radius*(theta-theta[0]), scan_coord=y[rows])
    return maps, dict(cx=float(cx), cz=float(cz), circle_radius_mm=float(radius),
                      fit=stats, raw_shape=list(x.shape), shape=list(shape),
                      raw_state_counts=np.bincount(raw_status.ravel(), minlength=5).tolist(),
                      grid_state_counts=np.bincount(grid_status.ravel(), minlength=4).tolist(),
                      repaired_cells=int(fill.sum()),
                      arc_step_mm=float(radius*step))


def normalized_blur(values, valid, sigma):
    numerator = gaussian_filter(np.where(valid, values, 0).astype(np.float32), sigma, mode="nearest")
    denominator = gaussian_filter(valid.astype(np.float32), sigma, mode="nearest")
    return numerator / np.maximum(denominator, 1e-4)


def prepare_features(radial):
    valid = np.isfinite(radial)
    # Median per section column removes the common omega profile; leave local heights in mm.
    profile = np.array([np.median(col[mask]) if mask.any() else 0.0
                        for col, mask in zip(radial.T, valid.T)], np.float32)
    reduced = profile[None, :] - radial
    # Similar physical scale along both grid axes despite differing sampling density.
    local = normalized_blur(reduced, valid, (2.8, 1.45))
    background = normalized_blur(reduced, valid, (30, 14))
    height = (local-background).astype(np.float32)
    height[~valid] = np.nan
    return height


def run_one(archive, sample, cache, width):
    if not re.fullmatch(r"[A-Z0-9]{10}", sample):
        raise ValueError("invalid sample ID")
    folder = cache / sample
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "meta.json").exists():
        if json.loads((folder / "meta.json").read_text(encoding="utf-8"))["shape"][1] != width:
            raise ValueError(f"{folder}: use a new cache for --width {width}")
        return
    started = time.perf_counter()
    coords, y = read_csv(archive, sample, folder)
    maps, meta = flatten(coords, y, width)
    del coords
    for name, matrix in maps.items():
        np.save(folder / f"{name}.npy", matrix)
    height = prepare_features(maps["radial"])
    np.save(folder / "height.npy", height)
    preview = np.asarray(np.clip(.5 + np.nan_to_num(height)/1.1, 0, 1)*255, np.uint8)
    Image.fromarray(preview).resize((768, 1360), Image.Resampling.BILINEAR).save(folder / "height_preview.png")
    meta["preprocess_seconds"] = round(time.perf_counter()-started, 2)
    save_json(folder / "meta.json", meta)
    print(sample, meta, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--samples", nargs="+")
    ap.add_argument("--width", type=int, default=2048)
    args = ap.parse_args()
    if not 100 <= args.width <= 12000:
        ap.error("width must be in [100, 12000]")
    for sample in args.samples or sample_ids(args.archive):
        run_one(args.archive, sample, args.cache, args.width)


if __name__ == "__main__":
    main()
