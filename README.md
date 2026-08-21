# Windowed Minority Guidance — reproducibility repository

Code and data for "Windowed Minority Guidance: Timestep-Localized Effects in
Diffusion Denoising Across a Six-Scale Guidance Sweep", submitted to the
NeurIPS 2026 Workshop on Principles of Generative Modeling (PriGM).

> **This repo is a starting skeleton, not the finished anonymized repo.**
> The files under `scripts/` are transcribed from the paper's own appendix
> (already disclosed there, so no confidentiality issue). The files you
> still need to add yourself are marked `[ADD YOUR FILE HERE]` below —
> nobody but you has access to those (private Kaggle notebooks, raw
> per-seed CSVs).

## What's already here
- `scripts/windowed_cond_fn.py` — the windowed classifier-guidance callback (zero-gradient outside the active window).
- `scripts/unet_feature_patch.py` — the patch exposing pooled 8x8 features from the feature-extractor UNet.
- `scripts/stats_analysis.py` — Wilcoxon signed-rank tests, rank-biserial effect size, bootstrap CIs on Δrel.
- `data/*/README.md` — the exact CSV schema and expected file names/row counts for each experiment, taken from your own notebook catalog.
- `NOTEBOOKS.md` — copy of your Kaggle notebook catalog (already non-identifying: no URLs with your username baked in below — see note inside).

## What YOU still need to add before anonymizing
1. **The full run-generation notebooks**, exported as `.py` or `.ipynb`, into `notebooks/` — only the illustrative `cond_fn` snippet was in the paper text, not the full sampling loop, checkpoint loading, or CSV-writing code. Strip Kaggle kernel URLs and your username from cell metadata before adding them (Kaggle: File → Download → clean the notebook JSON `metadata.kernelspec` / any embedded username fields, or just copy code cells into a plain `.py` file, which sidesteps the issue entirely).
2. **The raw per-seed CSVs**, into the matching `data/*/` folder (see each folder's README for exact filename/row-count expected — taken from `NOTEBOOKS.md`).
3. Anything else identifying: check `git log` for your name/email in commit authorship (Anonymous GitHub strips this automatically when it mirrors the repo, but double-check), and check filenames you might have used locally (e.g. anything with your name in it).

## Anonymization steps (do this last, right before submission)
1. Push this repo (with your real data/notebooks added) to a **new** GitHub repo — public, or private with a token if your Anonymous GitHub instance supports it.
2. Go to https://anonymous.4open.science → "New Submission" → paste the repo URL.
3. It generates a URL like `https://anonymous.4open.science/r/<random-id>/` — this hides commit author/owner metadata automatically.
4. Put that URL into the paper's `\url{https://anonymous.4open.science/r/PLACEHOLDER-ID/}` placeholder (Reproducibility appendix).
5. Sanity-check the anonymized link yourself in a private/incognito browser tab — confirm no name, no author username strings, nothing identifying anywhere in file contents, filenames, or the README.
6. After acceptance: de-anonymize (make the real repo public, swap the link in the camera-ready PDF).

## License
Choose and add a LICENSE file before making the repo public (MIT or Apache-2.0 are common for research code).
