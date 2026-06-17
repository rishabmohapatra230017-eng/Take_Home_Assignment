"""Spatial neighbour smoothing for per-plot shifts.

Drift is locally coherent: neighbouring plots are governed by the same control points so their
true shifts should be close. We KNN each plot's centroid, take the local median shift, and use
disagreement with neighbours as a confidence signal — a plot whose local fit matches its
neighbours is much more trustworthy than one that disagrees.

We do **not** replace each plot's shift with the neighbour median by default; the local fit is
usually the best per-plot estimate. We use neighbour disagreement only as a confidence feature,
and as a *fallback* shift when the per-plot signal is too weak to trust.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


@dataclass
class NeighbourSummary:
    plot_number: str
    neighbour_dx_median: float
    neighbour_dy_median: float
    disagreement_m: float        # |own shift − neighbour median| in metres
    n_neighbours: int


def neighbour_summaries(
    numbers: list[str],
    centroids: np.ndarray,    # (N, 2) in metres
    dxs: np.ndarray,
    dys: np.ndarray,
    fit_ok: np.ndarray,
    k: int = 20,
) -> pd.DataFrame:
    """For each plot, compute the median shift of its k nearest neighbours (excluding self) and
    the distance from its own shift to that median.

    Plots with `fit_ok=False` contribute nothing (their dx/dy are global-only) and their own
    summary uses a wider neighbourhood to compensate.
    """
    n = len(numbers)
    tree = cKDTree(centroids)
    # query k+1 to get self+neighbours
    _, idx = tree.query(centroids, k=min(k + 1, n))
    
    if idx.ndim == 1:
        idx = idx.reshape(n, -1)

    rows = []
    for i in range(n):
        nbrs = [j for j in idx[i] if j != i]
        # use only neighbours with a real local fit
        good = [j for j in nbrs if fit_ok[j]]
        if len(good) < 3:
            good = nbrs  # fall back if too few local fits
        if not good:
            rows.append(NeighbourSummary(numbers[i], 0.0, 0.0, 0.0, 0))
            continue
        ndx = float(np.median(dxs[good]))
        ndy = float(np.median(dys[good]))
        dis = float(np.hypot(dxs[i] - ndx, dys[i] - ndy))
        rows.append(NeighbourSummary(numbers[i], ndx, ndy, dis, len(good)))

    return pd.DataFrame([r.__dict__ for r in rows]).set_index('plot_number')
