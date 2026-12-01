"""Inspect unmodified Cartesian points near a candidate."""
import warnings

import numpy as np


def evidence(coords, status, meta, raw_box):
    x0, y0, x1, y1 = raw_box
    margin_y = min(52, max(18, (y1-y0)//2))
    margin_x = min(48, max(12, (x1-x0)//3))
    x0p, y0p = max(0, x0-margin_x), max(0, y0-margin_y)
    x1p, y1p = min(coords.shape[1], x1+margin_x), min(coords.shape[0], y1+margin_y)
    points = coords[y0p:y1p, x0p:x1p]
    codes = status[y0p:y1p, x0p:x1p]
    rr = np.hypot(points[..., 0]-meta["cx"], points[..., 1]-meta["cz"])
    rr[codes != 0] = np.nan
    y_slice = slice(y0-y0p, y1-y0p)
    x_slice = slice(x0-x0p, x1-x0p)
    surround = np.r_[rr[:y_slice.start], rr[y_slice.stop:]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        baseline = np.nanmedian(surround, axis=0) if surround.size else np.nanmedian(rr, axis=0)
    signed = baseline[None, :]-rr
    local = signed[y_slice, x_slice]
    steps = np.abs(np.diff(rr[y_slice, x_slice], axis=0))
    finite = local[np.isfinite(local)]
    jumps = steps[np.isfinite(steps)]
    features = dict(raw_valid_fraction=round(float(np.isfinite(rr[y_slice, x_slice]).mean()), 5),
                    raw_missing_fraction=round(float((codes[y_slice, x_slice] == 2).mean()), 5),
                    raw_h90_mm=round(float(np.percentile(finite, 90)), 5) if len(finite) else None,
                    raw_jump99_mm=round(float(np.percentile(jumps, 99)), 5) if len(jumps) else None)
    return features, signed, points, codes, (x0p, y0p, x1p, y1p)


def verify_category(candidate, native):
    high, jump = native["raw_h90_mm"], native["raw_jump99_mm"]
    if candidate == "bubble" and high is not None and high >= .07 and native["raw_valid_fraction"] >= .85:
        return "bubble"
    if (candidate == "debris" and jump is not None and jump >= .16
            and native["raw_missing_fraction"] >= .025):
        return "debris"
    return "review"
