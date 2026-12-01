"""Make unlabelled strips for manually choosing normal reference rows."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def render(cache, out):
    out.mkdir(parents=True, exist_ok=True)
    for file in sorted(cache.glob("*/height.npy")):
        h = np.load(file, mmap_mode="r")
        rows = [r for r in (2304, 2816, 3328, 3840, 4352, 4864, 5376, 5888, 6400)
                if r+256 <= h.shape[0]]
        sheet = Image.new("RGB", (1080, 125*len(rows)+35), "#f5f6f7")
        draw = ImageDraw.Draw(sheet)
        draw.text((16, 12), f"{file.parent.name} / |height|: dark/bright = -/+ 0.45 mm", fill="black")
        for i, r in enumerate(rows):
            pixels = (np.clip(.5+np.nan_to_num(h[r:r+256])/.9, 0, 1)*255).astype(np.uint8)
            band = Image.fromarray(pixels).resize((1024, 105), Image.Resampling.BILINEAR)
            sheet.paste(band, (50, 35+125*i))
            draw.text((10, 80+125*i), str(r), fill="black")
        sheet.save(out / f"{file.parent.name}.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    render(a.cache, a.out)
