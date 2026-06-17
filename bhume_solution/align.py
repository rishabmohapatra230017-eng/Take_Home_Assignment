"""Alignment via cross-correlation of plot rims against the boundary-hint raster.

Two-stage strategy:

1. GLOBAL shift — one FFT correlation between the union of all plot rims and the whole
   boundaries.tif. Robust because it averages over thousands of plots; immune to per-plot
   noise. Gives the dominant village-wide drift in one shot.

2. LOCAL refinement — per plot, a small cross-correlation in a tight window centred on the
   global shift. Recovers the residual local drift (a different control point governs each
   neighbourhood) and produces per-plot signal features:
     - sharpness     peak vs. corr-window distribution (peak / std)
     - support       fraction of the rim that lands on an edge after the shift
     - density       how much edge signal exists in this patch at all
     - shift_m       magnitude of the shift in metres
     - rim_pixels    rasterised rim mass (proxy for plot perimeter)

These are the raw features the confidence step turns into a single 0–1 number.

We work entirely in the boundaries.tif's CRS (EPSG:3857, metres) for clean shift arithmetic;
the predictions module converts back to EPSG:4326 at write-time.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterable

# pyrefly: ignore [missing-import]
import numpy as np
# pyrefly: ignore [missing-import]
import rasterio
# pyrefly: ignore [missing-import]
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.windows import from_bounds
from scipy.signal import fftconvolve
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform as shp_transform


@dataclass
class GlobalShift:
    """The village-wide drift from cadastre → imagery, in the boundaries-raster CRS."""
    dx_m: float
    dy_m: float
    peak_value: float
    centre_value: float          # corr at zero-shift (the 'no drift' counterfactual)
    improvement: float           # peak - centre; how much the village fit gained
    res_m: float                 # raster pixel size in metres


@dataclass
class LocalFit:
    """Per-plot residual fit on top of the global shift."""
    plot_number: str
    dx_m: float                  # total shift (= global + local residual)
    dy_m: float
    shift_m: float               # magnitude
    sharpness: float             # (peak - mean) / std over the search window
    support: float               # rim mass landing on edges, normalised by rim mass
    density: float               # mean edge value in the patch
    rim_pixels: int
    fit_ok: bool                 # False if patch was empty / off-imagery / rim too small


# ──────────────────────────────────────────────────────────────────────────────
# CRS helpers
# ──────────────────────────────────────────────────────────────────────────────

def _to_imagery_transformer(src) -> Transformer:
    return Transformer.from_crs('EPSG:4326', src.crs, always_xy=True)


def _reproject_geoms(src, geoms_4326: Iterable[BaseGeometry]) -> list[BaseGeometry]:
    tf = _to_imagery_transformer(src)
    return [shp_transform(lambda xs, ys, z=None: tf.transform(xs, ys), g) for g in geoms_4326]


# ──────────────────────────────────────────────────────────────────────────────
# Global shift
# ──────────────────────────────────────────────────────────────────────────────

def compute_global_shift(
    boundaries_path,
    geoms: list[BaseGeometry],
    max_shift_m: float = 40.0,
    verbose: bool = True,
) -> GlobalShift:
    """Estimate one (dx, dy) for the whole village by correlating all plot rims at once.

    Cheap (~10 s for a typical village), robust (~thousands of rims contribute), and gives the
    bulk of the IoU gain on top of which per-plot refinement adds a few %.
    """
    t0 = time.time()
    with rasterio.open(boundaries_path) as src:
        edges = src.read(1).astype(np.float32) / 255.0
        res = float(src.res[0])
        geoms_m = _reproject_geoms(src, geoms)
        if verbose:
            print(f'  [global] read {edges.shape} edge raster, res={res:.2f}m, '
                  f'edge frac={(edges>0.5).mean():.3f}')
        rim = rasterize(
            [(g.boundary, 1) for g in geoms_m],
            out_shape=edges.shape,
            transform=src.transform,
            all_touched=True,
            dtype=np.uint8,
        ).astype(np.float32)
        if verbose:
            print(f'  [global] rasterised {len(geoms_m)} plot rims '
                  f'({int(rim.sum()):,} rim pixels)')

        corr = fftconvolve(edges, rim[::-1, ::-1], mode='same')
        cy, cx = edges.shape[0] // 2, edges.shape[1] // 2
        max_px = int(np.ceil(max_shift_m / res))
        mask = np.zeros_like(corr, dtype=bool)
        mask[cy - max_px:cy + max_px + 1, cx - max_px:cx + max_px + 1] = True
        corr_masked = np.where(mask, corr, -np.inf)

        peak = np.unravel_index(corr_masked.argmax(), corr_masked.shape)
        dy_px, dx_px = peak[0] - cy, peak[1] - cx
        dx_m, dy_m = dx_px * res, -dy_px * res  # raster row grows downward (south)

        result = GlobalShift(
            dx_m=float(dx_m),
            dy_m=float(dy_m),
            peak_value=float(corr_masked[peak]),
            centre_value=float(corr[cy, cx]),
            improvement=float(corr_masked[peak] - corr[cy, cx]),
            res_m=res,
        )
        if verbose:
            print(f'  [global] dx={result.dx_m:+.2f} m  dy={result.dy_m:+.2f} m   '
                  f'peak={result.peak_value:.0f}  improvement={result.improvement:.0f} '
                  f'({100*result.improvement/result.centre_value:.1f}% over no-shift)   '
                  f'[{time.time()-t0:.1f}s]')
        return result


# ──────────────────────────────────────────────────────────────────────────────
# Per-plot local refinement
# ──────────────────────────────────────────────────────────────────────────────

def fit_one_plot(
    src,                                # open rasterio dataset for boundaries.tif
    plot_number: str,
    geom_4326: BaseGeometry,
    global_shift: GlobalShift,
    local_search_m: float = 12.0,
) -> LocalFit:
    """Refine the shift for one plot by searching ±local_search_m around the global shift."""
    tf = _to_imagery_transformer(src)
    geom_m = shp_transform(lambda xs, ys, z=None: tf.transform(xs, ys), geom_4326)

    # apply global shift to bbox, then pad by search radius + a little safety
    minx, miny, maxx, maxy = geom_m.bounds
    cx_m = (minx + maxx) / 2 + global_shift.dx_m
    cy_m = (miny + maxy) / 2 + global_shift.dy_m
    half_w = (maxx - minx) / 2 + local_search_m + 4.0
    half_h = (maxy - miny) / 2 + local_search_m + 4.0
    left, right = cx_m - half_w, cx_m + half_w
    bottom, top = cy_m - half_h, cy_m + half_h

    dl, db, dr, dt = src.bounds
    left, bottom = max(left, dl), max(bottom, db)
    right, top = min(right, dr), min(top, dt)
    if right <= left or top <= bottom:
        return LocalFit(plot_number, global_shift.dx_m, global_shift.dy_m,
                        float(np.hypot(global_shift.dx_m, global_shift.dy_m)),
                        0.0, 0.0, 0.0, 0, fit_ok=False)

    window = from_bounds(left, bottom, right, top, transform=src.transform)
    window = window.round_offsets().round_lengths()
    if window.width < 5 or window.height < 5:
        return LocalFit(plot_number, global_shift.dx_m, global_shift.dy_m,
                        float(np.hypot(global_shift.dx_m, global_shift.dy_m)),
                        0.0, 0.0, 0.0, 0, fit_ok=False)
    arr = src.read(1, window=window).astype(np.float32) / 255.0
    win_transform = src.window_transform(window)

    # rasterise the *globally-shifted* rim → the local search is now around (0, 0)
    from shapely.affinity import translate
    geom_shifted = translate(geom_m, global_shift.dx_m, global_shift.dy_m)
    rim = rasterize(
        [(geom_shifted.boundary, 1)],
        out_shape=arr.shape,
        transform=win_transform,
        all_touched=True,
        dtype=np.uint8,
    ).astype(np.float32)
    rim_mass = float(rim.sum())
    if rim_mass < 6:
        return LocalFit(plot_number, global_shift.dx_m, global_shift.dy_m,
                        float(np.hypot(global_shift.dx_m, global_shift.dy_m)),
                        0.0, 0.0, float(arr.mean()), int(rim_mass), fit_ok=False)

    corr = fftconvolve(arr, rim[::-1, ::-1], mode='same')
    res = float(src.res[0])
    max_px = int(np.ceil(local_search_m / res))
    cy_arr, cx_arr = arr.shape[0] // 2, arr.shape[1] // 2

    y0, y1 = max(0, cy_arr - max_px), min(arr.shape[0], cy_arr + max_px + 1)
    x0, x1 = max(0, cx_arr - max_px), min(arr.shape[1], cx_arr + max_px + 1)
    region = corr[y0:y1, x0:x1]
    if region.size == 0:
        return LocalFit(plot_number, global_shift.dx_m, global_shift.dy_m,
                        float(np.hypot(global_shift.dx_m, global_shift.dy_m)),
                        0.0, 0.0, float(arr.mean()), int(rim_mass), fit_ok=False)

    local_peak = np.unravel_index(region.argmax(), region.shape)
    py, px = local_peak[0] + y0, local_peak[1] + x0
    dy_px_local, dx_px_local = py - cy_arr, px - cx_arr
    local_dx_m = dx_px_local * res
    local_dy_m = -dy_px_local * res

    peak_val = float(corr[py, px])
    region_mean = float(region.mean())
    region_std = float(region.std()) + 1e-6
    sharpness = (peak_val - region_mean) / region_std
    support = peak_val / rim_mass
    density = float(arr.mean())

    total_dx = global_shift.dx_m + local_dx_m
    total_dy = global_shift.dy_m + local_dy_m
    return LocalFit(
        plot_number=plot_number,
        dx_m=float(total_dx),
        dy_m=float(total_dy),
        shift_m=float(np.hypot(total_dx, total_dy)),
        sharpness=float(sharpness),
        support=float(support),
        density=float(density),
        rim_pixels=int(rim_mass),
        fit_ok=True,
    )


def fit_all_plots(
    boundaries_path,
    plot_numbers: list[str],
    geoms: list[BaseGeometry],
    global_shift: GlobalShift,
    local_search_m: float = 12.0,
    verbose: bool = True,
) -> list[LocalFit]:
    """Per-plot refinement for the whole village. Sequential over plots, fast in practice
    because each correlation is tiny (~50×50 px)."""
    t0 = time.time()
    fits: list[LocalFit] = []
    with rasterio.open(boundaries_path) as src:
        n = len(plot_numbers)
        for i, (pn, g) in enumerate(zip(plot_numbers, geoms)):
            fits.append(fit_one_plot(src, pn, g, global_shift, local_search_m=local_search_m))
            if verbose and (i + 1) % 500 == 0:
                print(f'  [local] fit {i+1:>5}/{n} plots  [{time.time()-t0:.1f}s]')
    if verbose:
        ok = sum(f.fit_ok for f in fits)
        print(f'  [local] done: {ok}/{n} plots fit successfully  [{time.time()-t0:.1f}s]')
    return fits
