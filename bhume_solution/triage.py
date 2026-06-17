"""Triage by area: cheap signal that surfaces 'area is wrong' from 'placement is wrong'.

Per CONTRACT.md, the drawn outline's full recorded extent ≈ recorded_area + pot_kharaba. The
ratio `drawn / total_recorded` near 1.0 means the polygon is the right *size* and the only
question is *placement*. Far-from-1.0 is the signal that nudging it won't help — the geometry
itself disagrees with the record. We don't refuse to correct those (we still try the alignment),
but we record the ratio as a confidence feature: ratio_distance from 1.0 lowers confidence
because we're less sure the shape we're moving is the right shape.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def area_ratio_features(plots: pd.DataFrame) -> pd.DataFrame:
    """Return per-plot area features keyed by plot_number.

    Columns:
      - total_recorded_sqm: cultivable + pot_kharaba (both → sqm)
      - area_ratio: drawn / total_recorded  (NaN where no record)
      - area_log_dev: |log(ratio)|; 0 = perfect agreement, grows symmetrically either way
    """
    cult = plots['recorded_area_sqm'].fillna(0).astype(float)
    pot = plots['pot_kharaba_ha'].fillna(0).astype(float) * 10_000.0
    total = cult + pot
    drawn = plots['map_area_sqm'].astype(float)

    ratio = drawn / total.replace(0, np.nan)
    log_dev = np.abs(np.log(ratio.replace([np.inf, -np.inf], np.nan)))

    out = pd.DataFrame({
        'total_recorded_sqm': total.values,
        'area_ratio': ratio.values,
        'area_log_dev': log_dev.values,
    }, index=plots.index)
    return out
