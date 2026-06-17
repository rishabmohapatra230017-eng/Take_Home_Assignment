# AI transcripts — how I directed AI on this take-home

Per the submission contract: *"We expect AI used two ways: to understand the problem (web
chats), and to build the solution (coding tools). Keep them in /transcripts."*

This folder is the full reasoning trail.

---

## Files

- **`claude-opus-4.7-design-and-build.md`** — the complete chat with Claude Opus 4.7 on
  claude.ai where I worked out the approach and built the pipeline. This is the load-bearing
  one: the analysis of the assignment images, the back-and-forth on whether to trust per-plot
  fits vs. neighbour smoothing, the decision to flag rather than guess in built-up areas, and
  the actual code generation are all in here. Raw chat, in chronological order, nothing cut.

---

## How I used AI

Two distinct modes, in this order:

**Mode 1 — Understand.** I gave Claude the assignment website screenshots first (the
*Understand*, *The task*, *Get started*, *Test*, and *Submit* pages) and asked it to read the
problem before seeing any code. Goal: surface the rubric's actual incentives (calibration AUC
is what they "watch most"; restraint on control plots; method-over-results; Platinum tier =
no per-village tuning) before I started building. The opening analysis in the transcript is
that pre-code reasoning step.

**Mode 2 — Build.** Once I had the data + starter kit, I let Claude propose the pipeline
shape, drove a prototype FFT cross-correlation, *checked it against a shuffled-null baseline*
to test whether per-plot local fits were real signal or noise (they're real but weak — that
test is in the transcript), then refactored to the neighbour-smoothed design that ended up
shipping. Every threshold and weight in `confidence.py` was discussed before being committed.

---

## What's not in here

- No private data, no API keys, no anything that needed scrubbing.
- No separately-shared chat links — this take-home was done in one conversation on
  claude.ai, exported and committed as the markdown file above.
