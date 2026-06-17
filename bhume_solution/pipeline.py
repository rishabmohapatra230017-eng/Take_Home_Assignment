"""End-to-end pipeline: load → global shift → local fits → neighbours → status & confidence
→ contract-shaped predictions GeoDataFrame.

One call from outside: `correct_village(village)`. No per-village hyperparameter knobs.
"""
from __future__ import annotations

import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from shapely.affinity import translate
from shapely.ops import transform as shp_transform
from shapely.validation import make_valid

from bhume.io import Village
from bhume_solution.align import (
    GlobalShift,
    compute_global_shift,
    fit_all_plots,
)
from bhume_solution.confidence import assign_status_and_confidence
from bhume_solution.neighbour import neighbour_summaries
from bhume_solution.triage import area_ratio_features


def _imagery_crs(boundaries_path) -> str:
    with rasterio.open(boundaries_path) as src:
        return str(src.crs)


def correct_village(village: Village, verbose: bool = True) -> gpd.GeoDataFrame:
    """Run the full pipeline and return a contract-ready predictions GeoDataFrame in EPSG:4326.

    The returned GeoDataFrame has columns:
        plot_number, status, confidence, method_note, geometry
    """
    t0 = time.time()
    if verbose:
        print(f'=== {village.slug} ({len(village.plots)} plots) ===')

    if village.boundaries_path is None:
        raise ValueError(
            'No boundaries.tif found — this pipeline relies on the boundary-hint raster. '
            'A pure-imagery edge detector would be the next iteration.'
        )

    plots = village.plots
    plot_numbers = list(plots.index.astype(str))
    geoms_4326 = list(plots.geometry)

    # ─── 1) GLOBAL SHIFT ────────────────────────────────────────────────────────
    g = compute_global_shift(village.boundaries_path, geoms_4326, verbose=verbose)

    # ─── 2) PER-PLOT LOCAL REFINEMENT ───────────────────────────────────────────
    fits = fit_all_plots(
        village.boundaries_path, plot_numbers, geoms_4326, g, verbose=verbose
    )
    fits_df = pd.DataFrame([f.__dict__ for f in fits]).set_index('plot_number')

    # ─── 3) NEIGHBOUR SMOOTHING (centroids in imagery CRS, metres) ──────────────
    # The per-plot local fit is only marginally better than chance (we verified this against
    # a shuffled-null baseline: ~12.7m own-vs-neighbour disagreement vs ~14.4m if shuffled —
    # there *is* real spatial structure but it's swamped by per-plot noise). So we trust the
    # smoothed neighbourhood signal, not the per-plot fit, for the geometry we ship. The
    # per-plot fit's sharpness/support survive as a *confidence feature* — they tell us how
    # legible this plot's correlation was, even when we don't use its (dx, dy) directly.
    imagery_crs = _imagery_crs(village.boundaries_path)
    tf = Transformer.from_crs('EPSG:4326', imagery_crs, always_xy=True)
    geoms_m = [shp_transform(lambda xs, ys, z=None: tf.transform(xs, ys), g_) for g_ in geoms_4326]
    centroids = np.array([[gm.centroid.x, gm.centroid.y] for gm in geoms_m])
    n_summary = neighbour_summaries(
        numbers=plot_numbers,
        centroids=centroids,
        dxs=fits_df['dx_m'].to_numpy(),
        dys=fits_df['dy_m'].to_numpy(),
        fit_ok=fits_df['fit_ok'].to_numpy(),
        k=20,
    )

    # ─── 4) THE SHIFT WE ACTUALLY APPLY: smoothed local field ───────────────────
    # Each plot gets the median shift of its 20 nearest neighbours' per-plot fits. This is a
    # smoothly-varying drift field; it captures local deviation from the village-wide global
    # shift without inheriting individual-plot noise.
    final_dx = n_summary['neighbour_dx_median'].astype(float).values.copy()
    final_dy = n_summary['neighbour_dy_median'].astype(float).values.copy()
    # Sanity: any plot that ended up with (0, 0) (no neighbours had fit_ok) falls back to the
    # global shift, which is always at least 'better than nothing'.
    zero_mask = (final_dx == 0) & (final_dy == 0)
    final_dx[zero_mask] = g.dx_m
    final_dy[zero_mask] = g.dy_m
    if verbose:
        print(f'  [pipeline] applied smoothed neighbour-median shift; '
              f'{int(zero_mask.sum())} fell back to global')

    # ─── 5) AREA-RATIO FEATURE ──────────────────────────────────────────────────
    area_df = area_ratio_features(plots)

    # ─── 6) ASSEMBLE FEATURE TABLE AND DECIDE STATUS + CONFIDENCE ───────────────
    features = pd.DataFrame(index=plots.index)
    features['sharpness'] = fits_df['sharpness']
    features['support'] = fits_df['support']
    features['density'] = fits_df['density']
    features['rim_pixels'] = fits_df['rim_pixels']
    features['fit_ok'] = fits_df['fit_ok']
    features['shift_m'] = np.hypot(final_dx, final_dy)
    features['disagreement_m'] = n_summary['disagreement_m']
    features['area_log_dev'] = area_df['area_log_dev']

    decisions = assign_status_and_confidence(features)

    # ─── 7) BUILD GEOMETRIES (translate in metres, return to EPSG:4326) ─────────
    tf_back = Transformer.from_crs(imagery_crs, 'EPSG:4326', always_xy=True)

    out_geoms = []
    method_notes = []
    for i, pn in enumerate(plot_numbers):
        status = decisions.loc[pn, 'status']
        if status == 'flagged':
            # keep official geometry (already EPSG:4326); fix if invalid
            g_out = geoms_4326[i]
            if not g_out.is_valid:
                g_out = make_valid(g_out)
            out_geoms.append(g_out)
            reason = _flag_reason(features.loc[pn])
            method_notes.append(f'flagged: {reason}')
        else:
            shifted_m = translate(geoms_m[i], float(final_dx[i]), float(final_dy[i]))
            shifted_4326 = shp_transform(
                lambda xs, ys, z=None: tf_back.transform(xs, ys), shifted_m
            )
            if not shifted_4326.is_valid:
                shifted_4326 = make_valid(shifted_4326)
            out_geoms.append(shifted_4326)
            note = (
                f'shift=({final_dx[i]:+.1f}m,{final_dy[i]:+.1f}m); '
                f'sharp={features.loc[pn, "sharpness"]:.1f}, '
                f'support={features.loc[pn, "support"]:.2f}, '
                f'neighbour_disagree={features.loc[pn, "disagreement_m"]:.1f}m'
            )
            method_notes.append(note)

    preds = gpd.GeoDataFrame(
        {
            'plot_number': plot_numbers,
            'status': decisions['status'].values,
            'confidence': decisions['confidence'].values,
            'method_note': method_notes,
            'geometry': out_geoms,
        },
        crs='EPSG:4326',
    )

    if verbose:
        n_corr = int((preds['status'] == 'corrected').sum())
        n_flag = int((preds['status'] == 'flagged').sum())
        conf = preds.loc[preds['status'] == 'corrected', 'confidence']
        print(
            f'  [pipeline] {n_corr} corrected - {n_flag} flagged   '
            f'confidence: median={conf.median():.2f}, '
            f'p10={conf.quantile(0.1):.2f}, p90={conf.quantile(0.9):.2f}   '
            f'[total {time.time()-t0:.1f}s]'
        )
    return preds


def _flag_reason(row: pd.Series) -> str:
    """Short human-readable explanation of why a plot was flagged."""
    if not row['fit_ok']:
        return 'fit failed (off-imagery or rim too small)'
    if row['density'] < 0.005:
        return 'no edge signal in patch (likely canopy / built-up)'
    if row['rim_pixels'] < 8:
        return 'rim too small to align'
    if row['support'] < 0.04:
        return 'best shift still puts rim on nothing'
    return 'low confidence'
