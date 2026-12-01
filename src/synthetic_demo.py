"""Run a point-cloud-to-anomaly-map example using a generated tire cross section."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from detect import components, detect, features, suppress_texture
from preprocess import flatten, prepare_features


def simulate_scan():
    rng = np.random.default_rng(42)
    y, col = np.ogrid[:1664, :912]
    bump = 1.2 * np.exp(-0.5 * (((y-830)/12)**2 + ((col-504)/13)**2))
    phase = (y-0.34*col) * (2*np.pi/46)
    radius = 144 + 0.09*np.sin(phase) + rng.normal(0, 0.014, bump.shape) - bump
    angle = np.linspace(1.75, 4.53, radius.shape[1])
    coords = np.stack((radius*np.cos(angle)+8, radius*np.sin(angle)-5), axis=-1)
    coords[470:481, 148:152] = 0
    return coords.astype(np.float32), np.arange(len(coords))*0.25, (830, 504)


def run(output):
    coords, scan_positions, (row, point_col) = simulate_scan()
    maps, _ = flatten(coords, scan_positions, width=768)
    grid_col = int(maps["raw_to_grid"][row, point_col])
    grid_row = int(np.searchsorted(maps["source_row"], row))
    references = (0, 1280)
    height = prepare_features(maps["radial"])
    clean, _ = suppress_texture(height, references[0])
    feat, valid = features(clean, maps["grid_status"] == 2)
    score, _, _ = detect(feat, valid, references, "1shot", "synthetic")

    threshold = 12
    candidates = components(score, threshold)
    matches = [c for c in candidates if c["box"][0] <= grid_col < c["box"][2]
               and c["box"][1] <= grid_row < c["box"][3]]
    if not matches:
        raise RuntimeError("The synthetic bump did not match a detected component")

    region = (slice(grid_row-100, grid_row+100), slice(grid_col-110, grid_col+110))
    bounds = (region[1].start, region[1].stop, region[0].stop, region[0].start)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.85), layout="constrained")
    height_image = axes[0].imshow(clean[region], extent=bounds, cmap="coolwarm",
                                  vmin=-0.9, vmax=0.9)
    score_image = axes[1].imshow(score[region], extent=bounds, cmap="magma",
                                 vmin=0, vmax=max(2*threshold, matches[0]["score"]))
    for axis, title in zip(axes, ("Inward height after texture removal", "Fused anomaly score")):
        axis.set(title=title, xlabel="Angular grid column", ylabel="Scan row")
    left, top, right, bottom = matches[0]["box"]
    axes[1].add_patch(Rectangle((left,top), right-left, bottom-top, fill=False,
                                edgecolor="#69efd5", lw=1.6))
    fig.colorbar(height_image, ax=axes[0], label="mm", shrink=.83)
    fig.colorbar(score_image, ax=axes[1], label="Score", shrink=.83)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=140, facecolor="white")
    plt.close(fig)
    print(f"Synthetic bump at grid column {grid_col}, row {grid_row}")
    print(f"Matched candidate {matches[0]['box']}, score {matches[0]['score']:.2f}")
    print(f"Preview: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/synthetic.png"))
    run(parser.parse_args().output)
