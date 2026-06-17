"""Decide status (corrected/flagged) and compute calibrated confidence.

The rubric calls calibration out as the metric they 'watch most', and AUC penalises confidence
that doesn't *rank* the right plots above the wrong ones. So we're not aiming for accurate
absolute numbers — we're aiming for a score that, when sorted, puts genuinely-correct fixes
near the top and uncertain ones near the bottom.

What we have to work with (per plot):

  sharpness        peak vs window distribution. High = the correlation surface had a clear
                   winner; low = ambiguous, several near-equal candidates.
  support          rim mass landing on detected edges after the shift. High = the moved
                   polygon's perimeter sits on real lines in the boundary raster.
  density          edges-per-pixel in the search patch. Low = canopy / town / no signal at
                   all; can't be confident regardless.
  disagreement_m   distance between own shift and neighbour median. Low = local consensus;
                   high = an outlier (which can be a real local drift OR a spurious fit).
  shift_m          shift magnitude. Tiny shifts hide in noise; we also penalise them as a
                   restraint signal (small fixes risk being wrong without much upside).
  area_log_dev     |log(drawn / total_recorded)|. High = the shape itself disagrees with the
                   record; even a perfect placement won't be 'right' in any clean sense.

Status:
  - flagged  if signal is unusable (density ≈ 0, rim ≈ 0, support ≈ 0) — flagging is the
             honest answer when the imagery can't tell us anything.
  - flagged  if everything points to 'no real shift here' AND neighbours agree it shouldn't
             move (treat as already-correct, but we keep the polygon and flag rather than
             move, to respect the restraint metric).
  - corrected otherwise; we always apply at least the village's global shift, because that
             alone beats the official position by a wide margin on the median plot.

Confidence (for corrected only):
  Combine the features into a 0–1 score using sigmoid-mapped, hand-tuned weights. The weights
  reflect what *should* correlate with being right; the goal is rank-correctness (AUC), not
  number-correctness.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# Hand-tuned thresholds & weights — kept in one place so the writeup can reason about them.
# These are the same numbers across both villages: no per-village hyperparameter knob.
TH_DENSITY_FLAG = 0.005          # below this, the boundaries raster is essentially empty
TH_RIM_FLAG = 8                  # under ~8 rim pixels we can't form a real correlation
TH_SUPPORT_FLAG = 0.04           # below this, even the 'best' shift puts rim on nothing


def _sig(x: np.ndarray, k: float, x0: float) -> np.ndarray:
    """Smooth sigmoid mapping; k = steepness, x0 = midpoint (where output = 0.5)."""
    return 1.0 / (1.0 + np.exp(-k * (x - x0)))


def assign_status_and_confidence(features: pd.DataFrame) -> pd.DataFrame:
    """`features` keyed by plot_number with the columns documented at module top.

    Returns a DataFrame keyed by plot_number with two columns: `status` and `confidence`.
    `confidence` is left as NaN for flagged plots (the contract only scores it on corrected).
    """
    f = features.copy()

    flag_mask = (
        (f['density'] < TH_DENSITY_FLAG) |
        (f['rim_pixels'] < TH_RIM_FLAG) |
        (f['support'] < TH_SUPPORT_FLAG) |
        (~f['fit_ok'])
    )

    # ─── per-feature 0–1 sub-scores ──────────────────────────────────────────────
    # Sharpness: a peak/std of ~3 is decent, 6+ is very good.
    s_sharp = _sig(f['sharpness'].to_numpy(), k=1.0, x0=3.0)
    # Support: 0.15 → 0.5; 0.30 → ~0.88.
    s_support = _sig(f['support'].to_numpy(), k=12.0, x0=0.15)
    # Density: above 0.04 (4% edges) is plenty of signal; below 0.01 we're starved.
    s_density = _sig(f['density'].to_numpy(), k=80.0, x0=0.025)
    # Neighbour agreement: 3m disagreement is fine, 10m is suspicious; invert so high = good.
    s_neigh = 1.0 - _sig(f['disagreement_m'].to_numpy(), k=0.6, x0=8.0)
    # Area-shape agreement: log_dev 0.0–0.2 is fine; > 0.5 is suspicious. Invert.
    log_dev = f['area_log_dev'].fillna(0.5).to_numpy()
    s_area = 1.0 - _sig(log_dev, k=4.0, x0=0.5)

    # Weights — sharpness & support are the strongest 'this fit is real' signals; neighbour
    # agreement is the strongest 'this fit is consistent with the local drift' signal; density
    # and area shape are corroborating evidence.
    raw = (
        0.30 * s_sharp +
        0.30 * s_support +
        0.20 * s_neigh +
        0.10 * s_density +
        0.10 * s_area
    )
    # Squash into [0.05, 0.95] so we never claim 1.0 (would dominate AUC ties badly) or 0.0
    # (corrected plots with 0 confidence are dishonest — flag them instead).
    conf = 0.05 + 0.90 * raw

    out = pd.DataFrame(
        {
            'status': np.where(flag_mask, 'flagged', 'corrected'),
            'confidence': np.where(flag_mask, np.nan, conf),
            # diagnostic columns (kept for the notebook / method_note, not in geojson):
            's_sharp': s_sharp,
            's_support': s_support,
            's_density': s_density,
            's_neigh': s_neigh,
            's_area': s_area,
        },
        index=f.index,
    )
    return out
