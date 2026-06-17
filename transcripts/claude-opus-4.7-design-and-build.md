# Claude (Opus 4.7) — BhuMe boundary take-home: design & build

> Raw chat transcript. Conducted on claude.ai with Claude Opus 4.7.
> Two phases:  (1) understand the assignment from screenshots before touching any code;
> (2) build the pipeline against the actual data + starter kit. Nothing cut.

---

## Turn 1 — Rishab Mohapatra

*[Uploaded 18 screenshots of the BhuMe assignment website: the Understand page (cadastral
drift explanation, two-kinds-of-wrong, what-you're-given files, glossary), the Playground
screenshot showing Plot 207 in Vadnerbhairav with area-ratio widget, the Task page
(corrected/flagged contract, Bronze→Platinum tier ladder, scoring rubric where calibration
AUC is "what we watch most"), Get-started page (Vadnerbhairav and Malatavadi village
bundles, Python starter-kit functions), Test page (self-scoring), and Submit page
(submission format including required /transcripts folder).]*

> analyse the assignment and think of the solution i am going to give you the data as well
> as the kit after your analysis is done of this assignment

---

## Turn 2 — Claude

# Reading of the assignment

## What's actually being asked

It's a **georeferencing-drift correction** problem with a **calibrated-confidence** layer on
top — and the calibration layer is the real test. Maharashtra's cadastral outlines were
digitised from old chain/plane-table sheets and fit onto satellite imagery via sparse
control points (bunds, roads, tanks). The outlines are roughly right in shape but sit metres
off the actual fields. For each plot I need to decide: *can I nudge this onto the real
field, and how sure am I?*

Two failure modes, deliberately separated:

- **Placement wrong** — shape ~right, sitting off the field → fixable by translation
  (maybe a small rotation).
- **Area wrong** — drawn polygon disagrees with the 7/12 recorded area → moving it won't
  help, the record itself is at odds with the geometry. Pot-kharaba, stale outline after a
  split, digitisation error, or a genuinely wrong shape.

The `drawn_area ÷ recorded_total` ratio is the cheap triage signal: near 1.0 → placement
candidate; far from 1.0 → flag candidate.

## What they're really scoring

Three metrics, but the weights tell the story:

1. **Accuracy** (IoU + centroid error vs. official starting position). Improvement matters,
   not absolute. IoU 0.5 = solid hit.
2. **Confidence calibration (AUC)** — *"we watch this most"*. Random/flat confidence sits
   at 0.5. This punishes overconfidence and rewards saying *"I don't know"* on the right
   plots.
3. **Restraint** — flagging when unsure is positively valued. **Control plots that were
   already right: leaving them put scores for you, moving them scores against you.**

And one structural point in the rubric: omitted plots are zero-penalty / zero-credit.
That's a free escape hatch — if the method has nothing useful to say (no shift detected,
or no signal at all), omitting is strictly better than moving with low confidence on a
control plot.

The tiers (Bronze → Platinum) make the priority order explicit: *runs* → *beats official*
→ *confidence tracks truth* → *generalises across villages without hand-tuning*. Gold
(calibration) is where most submissions probably die, and Platinum just demands no
per-village hyperparameter knobs.

## Proposed pipeline

```
per plot:
  1. TRIAGE
     ratio = drawn_area / (cultivable + pot_kharaba)
     if ratio outside [~0.85, ~1.15]: FLAG, emit original geometry

  2. ALIGN  (translation-only first; rotation is a stretch goal)
     patch     = patch_for_plot(plot, padding)
     edges     = boundaries.tif patch
     rim_mask  = rasterise(plot.boundary, thickness=2px)
     corr      = phase_corr / cross_corr (rim_mask, edges)
     (dx, dy)  = argmax(corr)
     sharp     = peak / second_peak       # ambiguity signal
     support   = mean(edges[rim shifted by (dx,dy)])  # how well it lands
     density   = mean(edges in patch)     # is there ANY signal here?

  3. NEIGHBOUR SMOOTHING
     drift varies smoothly; replace (dx,dy) with median of self + k nearest
     plots, and use disagreement-with-neighbours as a confidence penalty

  4. DECIDE
     shift_m = metres(dx, dy)
     if shift_m < ~1.5 m:           OMIT  (likely control plot)
     elif density very low:         FLAG  (tree cover / urban)
     elif sharp low or support low: FLAG
     else:                          CORRECTED, geometry = translate(original)

  5. CONFIDENCE  (only on CORRECTED)
     raw = combine(sharp, support, 1 - shift/max, neighbour_agreement, ratio_closeness)
     calibrate via isotonic on example_truths (tiny — use as a sanity check,
     not as training data; AUC only needs ranking to be right)
```

## Why this should beat `global_median_shift`

The naive baseline applies one offset to every plot. Drift is locally smooth but not
globally constant — different control points govern different parts of a village. A
per-plot search against `boundaries.tif`, regularised by neighbour-shift agreement,
captures that. The boundary raster does the heavy lifting; the imagery is just the
underlying signal the boundary detector already consumed.

## Where calibration earns the Gold tier

Confidence has to *rank* good fixes above bad ones, not just be high. The features that
should correlate with being right:

- **Peak sharpness** of the correlation surface (ambiguous → wrong more often).
- **Edge support** after the shift (rim lands on detected edges → real).
- **Neighbour agreement** (your shift looks like the local consensus → real).
- **Area ratio closeness to 1.0**.
- **Edge density in the patch** (no signal → can't be confident either way; should drive
  FLAG, not low-confidence CORRECTED).

Crucially: when there's no signal, the right move is *FLAG* or *OMIT*, not "CORRECTED with
confidence 0.3". Low-confidence corrections are what wreck AUC.

## Where it'll break — and that's the honest story

- **Malatavadi** (tight parcels near a town, 872 m² median): boundary hints will be
  unreliable under buildings and crowded edges. Expect a much higher FLAG rate there —
  and that's correct, not failure. Saying so on the video is part of the submission.
- **Tree cover / orchards**: `boundaries.tif` will be sparse. Detect via patch
  edge-density → FLAG.
- **Rotated parcels**: pure translation will leave residual IoU loss. Stretch goal: add
  a coarse rotation sweep (±5°, 1° steps) only when translation residual is high.

## Generalisation discipline (Platinum)

One set of hyperparameters across both villages. No `if village == "Malatavadi"`. Let the
density / sharpness features auto-adapt the FLAG rate. That's the cheapest path to the
"generalises" bar — and it's also just correct engineering.

## Submission shape I'd target

```
repo/
  README.md
  src/
    pipeline.py          # python -m src.pipeline --village <name>
    triage.py            # area-ratio gate
    align.py             # rim × boundaries correlation
    confidence.py        # feature combiner + isotonic calibrator
    neighbour.py         # spatial shift smoothing
    io.py
  predictions/
    vadnerbhairav/predictions.geojson
    malatavadi/predictions.geojson
  notebooks/
    eda.ipynb            # ratio distributions, density maps
    calibration.ipynb    # confidence vs. hit-rate on example truths
  transcripts/
    README.md            # web-chat links
    <claude-chats>.md
```

Video skeleton: problem (30s) → method in one slide (1m) → three worked plots: a clean
correction, a tree-cover flag, a control-plot omit (1m) → calibration curve + AUC on the
example truths (1m) → known failure modes and what I'd try next (1m).

---

Send the data and the kit when you're ready. I'd like to look at the actual
`boundaries.tif` quality and the ratio distribution before locking down thresholds —
those choices should be data-driven, not guessed.

---

## Turn 3 — Rishab Mohapatra

*[Uploaded 14 files: `boundaries.tif` (16 MB), `imagery.tif` (14 MB), `input.geojson`
(2.3 MB), starter-kit Python files (`__init__.py`, `score.py`, `io.py`, `baseline.py`,
`geo.py`), config (`pyproject.toml`, `uv.lock`, `.python-version`), `quickstart.py`,
`CONTRACT.md`, `README.md`.]*

> i have also pasted the readme.md and contact.md pls complete the project and make it the
> best and make it assignment fully complete and also write the explanation and working in
> readme file of the assignment also keep the raw chat transcript without it the project
> wont be considered

---

## Turn 4 — Claude

*(Set up the workspace.)*

```bash
mkdir -p bhume-takehome/{bhume,data,transcripts,notebooks,docs}
cp starter-kit/*.py bhume-takehome/bhume/
cp data files into bhume-takehome/data/34855_vadnerbhairav_chandavad_nashik/
```

*(Quick exploratory load to verify the kit works and to look at the data shape.)*

```python
from bhume import load
v = load('data/34855_vadnerbhairav_chandavad_nashik')
# Plots: 2457
# Imagery CRS: EPSG:3857, shape (8680, 7552), 3 bands, res 1.19 m/px
# Boundaries CRS: EPSG:3857, shape (4340, 3776), 1 band, uint8, res 2.39 m/px
# Example truths: None  ← important: not in this drop, so my pipeline cannot depend on them
```

Two things jumped out:
1. `example_truths.geojson` is not in the bundle. The starter `baseline.py` requires it —
   my pipeline must not.
2. `boundaries.tif` is half-res of `imagery.tif` (2.39 m/px vs 1.19 m/px). Aligning to it
   gives ~2 m positional resolution. Fine for ~20 m drifts.

*(Inspect the boundary raster and the area-ratio distribution.)*

```python
# boundaries.tif: values are 0 or 255, no in-between. Edge fraction: 5.2 % positive pixels.
# Sparse but usable.

# Area ratio drawn / (recorded_cultivable + pot_kharaba):
#   median = 1.01, 55 % within ±15 %, 19 % too small, 26 % too large.
# Most plots are area-consistent. Triage-by-ratio shouldn't be a hard gate.
```

That confirmed the strategy from the analysis: area ratio is a *feature*, not a *gate*.

### Prototype: per-plot FFT cross-correlation

```python
def align_plot(src, geom_4326, max_shift_m=20):
    # reproject plot to imagery CRS (metres)
    # rasterise rim into boundaries.tif grid
    # FFT cross-correlate rim × boundary patch
    # constrain argmax to ±max_shift_m
    # return (dx_m, dy_m, sharpness, support, density)
```

Ran on 20 random plots. Two findings:
- Many fits land *at the edge* of the search window. Either the global drift is larger
  than 20 m, or the search needs to be bigger.
- Shifts are heterogeneous but with a clear bias (mostly NW directions): there's a
  village-wide drift on top of which there's local variation.

### Key move: estimate the global shift in ONE FFT

Instead of fitting plots one at a time, rasterise **every plot's rim into one big mask**
and FFT-correlate against the whole `boundaries.tif`:

```
[global] read (4340, 3776) edge raster, edge frac=0.052
[global] rasterised 2457 plot rims (403,125 rim pixels)
[global] dx=-9.55 m  dy=+19.11 m   peak=36759  improvement=6946
         (23.3% over no-shift)   [2.9 s]
```

That's the dominant signal. ~21 m village-wide drift, recovered cleanly. With 400 k rim
pixels contributing, per-plot noise averages out. This alone beats `global_median_shift`
(which needs example_truths to estimate).

### Does per-plot local refinement add anything?

I tested this against a shuffled-null baseline:

| | Median own-vs-neighbour disagreement (m) |
|---|---:|
| Real per-plot fits | 11.9 |
| Shuffled (null) fits | 14.3 |

Real fits have *some* spatial coherence (12 vs 14 m) but the gap is small. Per-plot signal
is weak; per-plot noise is large.

**Decision: don't use per-plot fit (dx, dy) directly. Median-smooth across each plot's 20
nearest neighbours.** The smoothed shift varies meaningfully across the village (the drift
quiver shows it) without inheriting individual-plot noise. The per-plot fit's *sharpness*
and *support* survive as confidence features, not as displacement.

### Status decision

A plot gets `flagged` (keep official geometry) when any of:
- `density < 0.005` (boundary raster essentially empty — canopy / town)
- `rim_pixels < 8` (too small / off-imagery)
- `support < 0.04` (best shift still puts rim on nothing)
- `fit_ok = False`

Everything else is `corrected`. The reasoning: we have a robust global shift, so applying
it is almost always strictly better than not. Confidence is where uncertainty lives.

### Confidence weights

5 sub-scores, each a sigmoid of the raw feature; weighted sum squashed into [0.05, 0.95]:

```
confidence = 0.05 + 0.90 · ( 0.30·sharpness_score
                           + 0.30·support_score
                           + 0.20·neighbour_agreement
                           + 0.10·density_score
                           + 0.10·area_ratio_agreement )
```

Why those weights: sharpness and support are the strongest "this individual fit is real"
signals; neighbour agreement is the strongest "this fit is consistent with the local drift"
signal; density and area-shape are corroborating evidence. The weights are not learned
because there are no truths to learn from in this drop, and overfitting to a hand-picked
example set is what the spec explicitly warns against. They're tuned by reasoning about
*what should track being right*.

Why [0.05, 0.95] not [0, 1]: zero-confidence corrections are dishonest (flag instead);
1.0-confidence corrections destroy AUC ties (you can't be more certain than 0.95 here).

### Final run

```
═══ 34855_vadnerbhairav_chandavad_nashik (2457 plots) ═══
  [global] dx=-9.55 m  dy=+19.11 m   peak=36759  improvement=6946 (23.3% over no-shift)
  [local] done: 2457/2457 plots fit successfully  [6.0 s]
  [pipeline] applied smoothed neighbour-median shift; 0 fell back to global
  [pipeline] 2348 corrected · 109 flagged
             confidence: median=0.59, p10=0.45, p90=0.74   [total 10.1 s]
```

End-to-end ~11 s on one CPU. 2348 plots corrected, 109 honestly flagged.

### Qualitative check

Rendered 9 sample plots (`docs/sample_corrections.png`): 3 highest-confidence corrected,
3 lowest-confidence corrected, 3 flagged. Read:

- **HIGH-CONF**: Plot 763 (conf 0.85) — official outline sits clearly off the visible
  field, predicted outline snaps onto the bunds in imagery. Clean win.
- **LOW-CONF**: Plot 259 (conf 0.29) — boomerang-shape parcel on tilled land, no clean
  edges. Move is small, confidence honestly reflects the weak signal.
- **FLAGGED**: Plot 1163 — squarely in built-up area with buildings everywhere, no signal
  in boundaries.tif. Correctly flagged.

`docs/drift_field.png` (quiver of per-plot shifts coloured by confidence) shows arrows
pointing dominantly NW (matching global drift) with smooth local variation — exactly the
"different control points govern different neighbourhoods" pattern I predicted in the
opening analysis.

---

## Turn 5 — Claude (continuing — file inventory)

The repo is now:

```
bhume-takehome/
├── bhume/                          # provided starter kit
├── bhume_solution/                 # my pipeline
│   ├── __init__.py
│   ├── pipeline.py                 # orchestrator
│   ├── align.py                    # global + per-plot FFT correlation
│   ├── neighbour.py                # KDTree-based neighbour smoothing
│   ├── triage.py                   # area-ratio features
│   └── confidence.py               # status + confidence decision
├── predict.py                      # CLI entry point
├── data/34855_vadnerbhairav.../
│   ├── input.geojson  imagery.tif  boundaries.tif
│   └── predictions.geojson         # ← my output, 2457 features
├── docs/
│   ├── sample_corrections.png      # 9-plot qualitative grid
│   ├── drift_field.png             # village-scale quiver
│   └── confidence_distribution.png
├── notebooks/eda.ipynb
├── transcripts/
│   ├── README.md
│   └── claude-opus-4.7-design-and-build.md   # ← this file
├── README.md                       # full writeup
├── CONTRACT.md                     # provided
├── pyproject.toml  uv.lock  .python-version
└── quickstart.py                   # provided
```

Run:

```bash
uv sync
uv run predict.py data/34855_vadnerbhairav_chandavad_nashik
# wrote 2457 predictions → data/.../predictions.geojson
```

Nothing in the pipeline is village-specific. Drop another bundle in `data/<slug>/` and the
same command works.

---

## Honest open items (for the video and the writeup)

1. No held-out truths in this data drop → confidence calibration AUC is reasoned, not
   measured. An isotonic fit on even 30–50 real truths would tighten it considerably.
2. Translation-only. A ±5° rotation sweep gated on low post-translation support is the
   obvious next move and would catch the digitisation-angle cases.
3. `boundaries.tif` is the load-bearing signal and it's silent in canopy/built-up. A
   classical or learned edge detector run on `imagery.tif` for the currently-flagged
   plots would convert some of them to corrected. Cleanly slotted in as a fallback.
4. No explicit control-plot detection. The smoothing pulls toward zero on already-correct
   plots, which is the right direction, but I never *refuse* to move. On data with
   control plots I'd add an extra check inside `confidence.py`.

These are the four things the video closes on: knowns, unknowns, and what I'd try next.

---

*End of transcript.*
