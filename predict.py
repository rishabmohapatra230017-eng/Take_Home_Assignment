#!/usr/bin/env python3
"""Run the BhuMe boundary-correction pipeline on a village bundle.

Usage:
    uv run predict.py data/<village_slug>
    uv run predict.py data/<village_slug> --no-score    # skip self-score

Produces:
    data/<village_slug>/predictions.geojson

If example_truths.geojson is present, also prints the self-score against it (a directional
check, not a grade — the public sample is small and has no control plots).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from bhume import load, write_predictions, score
from bhume_solution import correct_village


def main() -> None:
    p = argparse.ArgumentParser(description='BhuMe boundary correction')
    p.add_argument('village_dir', type=str, help='path to data/<village_slug>')
    p.add_argument('--no-score', action='store_true',
                   help='skip the self-score even if example_truths exist')
    p.add_argument('--out', type=str, default=None,
                   help='output path (default: <village_dir>/predictions.geojson)')
    args = p.parse_args()

    village = load(args.village_dir)
    preds = correct_village(village)

    out = Path(args.out) if args.out else Path(args.village_dir) / 'predictions.geojson'
    write_predictions(out, preds)
    print(f'\nWrote {len(preds)} predictions -> {out}')

    if village.example_truths is not None and not args.no_score:
        print()
        print(score(preds, village))
    elif village.example_truths is None:
        print('(No example_truths.geojson — skipping self-score. '
              'This is expected for the live take-home.)')


if __name__ == '__main__':
    main()
