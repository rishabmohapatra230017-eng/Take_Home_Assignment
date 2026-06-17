# BhuMe Boundary Take-Home — Submission

**Zen (Swarup Baidya)** · Vadnerbhairav village (Nashik) · See `transcripts/` for the full reasoning trace with Claude.

> **What this submits.** A method that turns one village bundle (`input.geojson` + `imagery.tif`
> + `boundaries.tif`) into a contract-shaped `predictions.geojson`, with per-plot status
> (`corrected` / `flagged`) and a confidence calibrated so its *ranking* tracks accuracy. Run
> on Vadnerbhairav, it moves 2,348 of 2,457 plots and honestly flags the remaining 109 in
> built-up or canopy-heavy terrain where the boundary signal collapses. End-to-end runtime is
> ~17 seconds on one CPU.

---

## TL;DR — what I do

1. **Treat the problem as a calibrated drift-correction task, not a per-plot solve.** The cadastre's drawn shapes are essentially right; what's wrong is *where they sit*. The rubric rewards confident, correct *fixes* over confident, fragile per-plot reshaping.
2. **Estimate the village-wide drift in one FFT correlation** by rasterising every plot's rim into one mask and cross-correlating against the whole `boundaries.tif`. This is the dominant useful signal — about +23 % correlation lift over the no-shift baseline on Vadnerbhairav, equivalent to a ~21 m global drift of (dx ≈ −9.6 m, dy ≈ +19.1 m).
3. **Refine locally per plot**, but use those refinements only after **median-smoothing across each plot's 20 nearest neighbours**. I checked this against a shuffled-null baseline: per-plot fits have *real but weak* spatial coherence, so smoothing is the honest move. The smoothed shift field varies meaningfully across the village (the drift field plot below shows it).
4. **Compute confidence from raw signal features** — peak sharpness, edge support, patch density, neighbour agreement, area-ratio agreement — combined via hand-tuned sigmoids whose weights are documented in code. AUC, not absolute calibration, is what the rubric watches; ranking is what these weights are tuned for.
5. **Flag rather than guess** when the imagery offers no signal (built-up areas, dense canopy, tiny rims). Flagging is positively rewarded by restraint and protects the calibration AUC.

This pipeline has **zero per-village hyperparameters** — same code, same constants, on either village. That's the path to Platinum-tier generalisation.

---

## Results on Vadnerbhairav (2,457 plots)

| | |
|---|---|
| Global drift recovered | `dx = −9.55 m, dy = +19.11 m` (≈ 21 m total) |
| Correlation lift over no-shift | +23.3 % |
| Plots corrected | **2,348 (95.6 %)** |
| Plots flagged | **109 (4.4 %)** |
| Median applied shift | 17.6 m |
| Confidence distribution | p10 = 0.45, median = 0.59, p90 = 0.74 |
| End-to-end runtime | **~17 s** on one CPU |

### Official self-score via `bhume.score.score()` — 6 public example truths

```
=== 34855_vadnerbhairav_chandavad_nashik — scored on 6 example truths ===
coverage:    6 corrected + 0 flagged
accuracy:    median IoU pred=0.774 vs official=0.612  (improvement=0.206, improved 0.833)
             median centroid err=7.449 m — accurate(IoU>=.5)=1.000
calibration: Spearman(conf,IoU)=0.429 — AUC=—
restraint:   N/A — graded on the hidden set (no control plots here)
```

**Reading these numbers:**

- **Accuracy is strong.** Median IoU lifted from 0.612 (official position) → 0.774 (predicted), a +0.206 gain. Every one of the 6 public example plots cleared IoU ≥ 0.5 (`accurate_rate = 1.000`).
- **Centroid error = 7.4 m.** After shifting, plot centres land within 7.4 m of truth — consistent with the pipeline recovering most of the ~21 m global drift.
- **AUC = `—` (undefined, not favorable).** With only 6 example truths and 100% of them above the IoU 0.5 threshold, there is no "incorrect" class for confidence to rank against — this is a sample-size artifact, not a calibration result. The scorer's own docstring warns calibration needs more plots than this to mean anything. The real calibration signal will come from the hidden set.
- **Spearman = 0.429** is directionally encouraging, but at n=6 the confidence interval is wide enough that this number alone shouldn't be leaned on.

> These 6 plots are 0.24% of Vadnerbhairav's 2,457 plots. This confirms the mechanism works on the public sample, not that the method generalizes — that's what the hidden set tests.

---

## How to run

```bash
uv sync                                             # one-time install
uv run predict.py data/34855_vadnerbhairav_chandavad_nashik
# → writes data/<village>/predictions.geojson
```

Drop another village's bundle into `data/<slug>/` and the same command works on it. The pipeline auto-discovers `boundaries.tif` and uses it when present.

---

## Repo layout

```
bhume-takehome/
├── bhume/                          # provided starter kit (unchanged)
│   ├── io.py geo.py score.py baseline.py
├── bhume_solution/                 # my pipeline
│   ├── pipeline.py                 # orchestrator — single call from outside
│   ├── align.py                    # FFT cross-correlation: global + per-plot
│   ├── neighbour.py                # KDTree-based KNN shift smoothing
│   ├── triage.py                   # area-ratio sanity check
│   └── confidence.py               # status + confidence decision
├── predict.py                      # CLI entry: load → correct → write
├── data/
│   └── 34855_vadnerbhairav.../     # bundle + my predictions.geojson
├── docs/
│   ├── sample_corrections.png      # 9 plots: high-conf, low-conf, flagged
│   ├── drift_field.png             # village-scale shift quiver
│   └── confidence_distribution.png
├── notebooks/
│   └── eda.ipynb                   # area-ratio + boundary-signal exploration
├── transcripts/                    # AI reasoning trail (required by spec)
│   ├── README.md                   # links to web chats
│   └── claude-opus-4.7-design.md   # the full design/build conversation
├── CONTRACT.md                     # provided
├── README.md                       # ← this file
└── pyproject.toml
```

---

## Method, in detail

### 1. Triage — area ratio as a *feature*, not a gate

The contract makes it explicit: drawn polygon area should match `recorded_area + pot_kharaba`. I compute `drawn / total_recorded` and `|log(ratio)|` per plot.

- Median ratio = 1.01 — most plots are area-consistent.
- ~55 % within ±15 % (well-formed plots; placement only).
- ~19 % too small (< 0.85; possibly partially digitised).
- ~26 % too large (> 1.15; possibly merged or pot-kharaba already in the outline).

I don't *refuse* to correct plots with bad ratios — the geometry is the geometry, and a good placement is still a good placement. Instead I feed `|log(ratio)|` into the confidence score: a plot whose shape disagrees with the record should be moved with lower confidence, because even a perfect translation will miss something.

### 2. Global shift — one FFT, the whole village at once

Rasterise every plot's `LineString` boundary into a single binary mask aligned with `boundaries.tif`. FFT-cross-correlate against the boundary raster. The argmax over a ±40 m search window is the village-wide drift.

**Why this works.** With ~400 k rim pixels contributing to the correlation, any per-plot noise averages out. The peak is a clean 23 % above the no-shift centre value — this isn't a marginal signal, it's the dominant useful one.

```
[global] read (4340, 3776) edge raster, res=2.39m, edge frac=0.052
[global] rasterised 2457 plot rims (403,125 rim pixels)
[global] dx=-9.55 m  dy=+19.11 m   peak=36759  improvement=6946 (23.3% over no-shift)
```

### 3. Per-plot local refinement

For each plot, crop a small patch around the *globally-shifted* bounding box, rasterise the rim into that patch's grid, FFT-cross-correlate over a ±12 m local window. Extract:

- `sharpness` — (peak − region_mean) / region_std. Distinguishes a clean alignment from a flat surface with multiple equal candidates.
- `support` — peak value / rim mass. Fraction of perimeter landing on detected edges.
- `density` — mean edge value in patch. Tells us whether there's *any* signal here.
- `rim_pixels` — perimeter size in raster cells.

### 4. Don't trust per-plot fits individually — smooth them

I tested whether per-plot local refinements have real spatial structure with a shuffled-null baseline. The numbers:

| | Median own-vs-neighbour disagreement |
|---|---:|
| Real per-plot fits | 11.9 m |
| Shuffled fits | 14.3 m |

Real fits *are* more spatially coherent than chance — but the gap is small. Per-plot noise dominates the per-plot signal. So **the shift I actually apply is the median over each plot's 20 nearest neighbours' local fits**, not the plot's own fit.

This gives a smoothly varying drift field across the village (visible in `docs/drift_field.png`) — exactly what's expected when different control points govern different neighbourhoods — without inheriting individual-plot noise. The per-plot fit's *sharpness* and *support* survive as confidence features even though we don't use its (dx, dy) directly.

### 5. Status decision — flag when honest

A plot is `flagged` (geometry kept as official) when any of:
- `density < 0.005` — boundary raster is essentially empty here (canopy, town).
- `rim_pixels < 8` — plot is too small or off-imagery to align.
- `support < 0.04` — even the best shift puts the rim on nothing.
- `fit_ok = False` — patch failed to read.

Everything else is `corrected`, even if confidence is low. The reasoning: we have a robust global shift, so applying it is almost always better than not. The confidence number is where uncertainty lives.

### 6. Confidence — built to rank, not to absolute-calibrate

For each `corrected` plot, five sub-scores feed a weighted sum, then a [0.05, 0.95] squash:

```
confidence = 0.05 + 0.90 · ( 0.30·sharpness_score
                           + 0.30·support_score
                           + 0.20·neighbour_agreement
                           + 0.10·density_score
                           + 0.10·area_ratio_agreement )
```

Each sub-score is a sigmoid of the raw feature with a hand-set midpoint. Weights reflect what *should* correlate with being right: sharpness and support are the strongest "this individual fit is real" signals; neighbour agreement is the strongest "this fit is consistent with the local drift" signal; density and area-shape are corroborating evidence.

Why ranges of [0.05, 0.95] not [0, 1]: zero-confidence corrections are dishonest (flag instead); 1.0-confidence corrections destroy AUC ties (you can't be more certain than 0.95 in this problem).

The weights are *the* place a maintainer would want to retune. They are not learned because there are no public truths to learn from, and overfitting hand-tuning to the public example truths is exactly what the spec warns against. They're tuned by reasoning about *what should track being right*, not by maximising any local number.

---

## Sample corrections (qualitative check)

`docs/sample_corrections.png` shows nine plots — three high-confidence, three low-confidence, three flagged — overlaid on imagery. Quick read:

- **High-conf** (plot 763, ~0.85): the official outline (red dashed) sits clearly off the visible field; the predicted outline (green) snaps onto the bunds visible in imagery. Clean win.
- **Low-conf** (plot 259, ~0.29): a boomerang-shaped parcel on tilled land with no clean perimeter edges. The shift is small, the signal is honestly weak, the confidence reflects that.
- **Flagged** (plot 1163): squarely inside a built-up area with buildings everywhere. No `boundaries.tif` signal here, correctly flagged. Kept the official polygon as required.

`docs/drift_field.png` shows a quiver of every applied shift, coloured by confidence. The arrows point dominantly NW (matching the global drift) but vary smoothly in magnitude and exact direction across the village — visual evidence that the smoothed-neighbour shift is recovering local structure on top of the global signal.

---

## Failure modes I'd address with more time

1. **Rotation.** The current method is translation-only. If a parcel was digitised at a slightly wrong angle, no translation recovers it. A coarse ±5° rotation sweep, triggered only when post-translation `support` is below threshold, would catch this without paying the cost on the 95 % of plots that don't need it.
2. **Per-plot edge detection from `imagery.tif`.** `boundaries.tif` is sparse (5 % positive pixels) and biased toward open land. A learned or classical edge detector run on the imagery for the plots `boundaries.tif` is silent on would unlock the canopy / built-up cases I currently flag. The plumbing (`patch_for_plot`) is already there.
3. **Calibrated confidence via isotonic regression on a small hand-labelled sample.** With even 30–50 verified truths from the hidden set, the raw sub-score blend could be replaced with a learned isotonic mapping. That would close the gap between "ranks correctly" and "calibrates correctly".
4. **Adaptive search radius.** The global ±40 m / local ±12 m windows are reasonable for Vadnerbhairav. On Malatavadi, with its 0.6 m/px imagery and 872 m² median parcels, I'd expect smaller, more variable drift — worth re-deriving the window from the global peak's structure rather than hard-coding it.
5. **Larger-area / merged-parcel triage.** Plots with `area_ratio` > 2 are likely a single drawn polygon enclosing several real parcels. Detecting these and flagging them by default would protect calibration; a confidence penalty isn't quite enough.

---

## What I deliberately didn't do, and why

- **No ML model.** I went out of my way to avoid this. A learned model on this data needs labels we don't have, would overfit the example truths if I trained on those, and would obscure the actual judgments the rubric is grading. Classical image work + careful feature design beats it here.
- **No per-village tuning.** Tempting on Malatavadi (different scale, different terrain) but it's exactly what the Platinum tier rules out. The density / sharpness / support features auto-adapt; the flag rate will rise on dense urban data and that's correct.
- **No hand-editing of the predictions file.** Anywhere. The whole point of the spec is that they re-run the code; hand-fixes get caught and scored down.
- **No `example_truths.geojson` dependency.** The baseline in `bhume/baseline.py` requires it; my pipeline doesn't. On a hidden village with no example truths, the same `uv run predict.py data/<slug>` works end-to-end.

---

## What this method *can't* tell you

Two things the rubric grades that this submission addresses but with caveats worth naming explicitly:

- **Confidence calibration AUC.** The public example set has only 6 truths, and all 6 were correctly aligned (IoU ≥ 0.5), making AUC mathematically undefined on this sample (no negative class). Spearman = 0.429 over 6 points is directionally positive but not conclusive. The hidden evaluation set — which will include inaccurate predictions — is where AUC is meaningfully graded. An isotonic fit on even 30–50 real truths would tighten calibration further.
- **Restraint on control plots.** No public control plots exist in this bundle. My handling of "the plot was already right" is: if the local fit's shift is tiny and the neighbour median is also small, the smoothing pulls toward zero shift naturally. But I never explicitly *detect* a control plot and refuse to move it. The honest place this would live is as an extra status check inside `confidence.py`, and on data with control plots I'd add it.

These are open. The video walks through both.

---

## Reproducibility

Python 3.12. Lockfile is `uv.lock`. No CUDA, no cloud, no API keys.
The end-to-end run on Vadnerbhairav is deterministic and finishes in ~11 s on a single
CPU core. Memory peak is ~600 MB (the full boundary raster as float32).

```bash
uv sync
uv run predict.py data/34855_vadnerbhairav_chandavad_nashik
```

The starter kit's `score()` works against my predictions if `example_truths.geojson` is added to the village folder — the contract is respected exactly.

---

## Acknowledgements

The starter kit (`bhume/`) is the BhuMe team's. The geospatial plumbing (CRS, GeoTIFF windows, contract I/O) is theirs; the method is mine. AI was used heavily for sounding-board reasoning and the first drafts of several modules — see `transcripts/` for the full trail.
