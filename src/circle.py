"""Estimate a cross-section circle using a robust radial least-squares fit."""
import numpy as np


def fit_scan_circle(coords, valid):
    row_ids = np.flatnonzero(valid.sum(axis=1) >= 3)
    if row_ids.size == 0:
        raise ValueError("Circle fitting needs a scan line with at least three points")

    def sample_row(row):
        columns = np.flatnonzero(valid[row])
        if columns.size > 100:
            indices = np.floor(np.linspace(1, columns.size, 100) + 0.5).astype(int) - 1
            columns = columns[indices]
        return coords[row, columns]

    points = np.concatenate([sample_row(row) for row in row_ids]).astype(np.float64)
    squared_norm = np.einsum("ij,ij->i", points, points)
    design = np.c_[points, np.ones(len(points))]
    params, _, rank, _ = np.linalg.lstsq(design, -squared_norm, rcond=None)
    if rank != 3:
        raise ValueError("Circle fitting needs non-collinear points")

    center = -0.5 * params[:2]
    epsilon = np.finfo(float).eps
    radius = np.sqrt(max(epsilon, np.dot(params[:2], params[:2]) - 4 * params[2])) / 2
    scale = np.nan
    for _ in range(8):
        displacement = points - center
        distance = np.maximum(np.hypot(*displacement.T), epsilon)
        errors = distance - radius
        centered = errors - np.median(errors)
        scale = 1.4826 * np.median(np.abs(centered))
        if scale < 1e-10:
            break

        # Tukey bisquare limits the effect of atypical radial measurements.
        standardized = centered / (4.685 * scale)
        sqrt_weight = np.maximum(1 - np.minimum(np.abs(standardized), 1)**2, 1e-4)
        jacobian = np.c_[-displacement / distance[:, None], -np.ones(len(points))]
        correction = np.linalg.lstsq(jacobian * sqrt_weight[:, None],
                                     -errors * sqrt_weight, rcond=None)[0]
        center += correction[:2]
        radius += correction[2]
        if np.linalg.norm(correction) < 1e-9:
            break

    if radius <= 0 or not np.isfinite([*center, radius]).all():
        raise ValueError("Circle fitting did not produce a finite positive radius")
    stats = {"sampleCount": len(points), "rowCount": len(row_ids), "robustSigma": float(scale)}
    return float(center[0]), float(center[1]), float(radius), stats
