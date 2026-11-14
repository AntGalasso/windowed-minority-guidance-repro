# Windowed Minority Guidance — Reproducibility Repository

Code, experimental data, and analysis scripts for:

> **Windowed Minority Guidance: Timestep-Localized Effects in Diffusion Denoising**

This repository contains the implementation, experimental outputs, and statistical analysis underlying the results reported in the paper.

## Repository structure

```
.
├── README.md
├── NOTEBOOKS.md
├── requirements.txt
├── scripts/
│   ├── windowed_cond_fn.py
│   ├── unet_feature_patch.py
│   └── stats_analysis.py
├── notebooks/
│   ├── windowed-minority-guidance-extended.ipynb
│   ├── wmg-fid-sweep.ipynb
│   └── wmg-sliding-window.ipynb
└── data/
    ├── multi_scale/
    ├── robustness/
    └── sliding_window/
```

## What's included

- `scripts/windowed_cond_fn.py` — the windowed classifier-guidance callback: zero classifier gradient outside the active guidance window, no architectural modification to the sampler.
- `scripts/unet_feature_patch.py` — the patch exposing pooled 8x8 features from the feature-extractor UNet, required by the minority classifier.
- `scripts/stats_analysis.py` — Wilcoxon signed-rank tests, rank-biserial effect sizes, and paired-seed bootstrap confidence intervals on the relative effect Δrel, generalized across all six swept guidance scales.
- `notebooks/windowed-minority-guidance-extended.ipynb` — generates the six-scale multi-scale sweep.
- `notebooks/wmg-fid-sweep.ipynb` — generates the independent-seed robustness experiment (seeds 51–100, scale 3.5).
- `notebooks/wmg-sliding-window.ipynb` — generates the sliding-window experiment.
- `data/multi_scale/`, `data/robustness/`, `data/sliding_window/` — the raw per-seed CSV outputs from each of the three experiments above.

## Experiments

### Multi-scale guidance sweep

Five conditions — `baseline`, `minority-early`, `minority-mid`, `minority-late`, `minority-full` — evaluated at six guidance scales: 0.5, 1.0, 2.0, 3.5, 5.0, 7.0. Each of the six CSVs in `data/multi_scale/` contains 250 rows (50 seeds × 5 conditions).

### Independent-seed robustness experiment

The same five conditions at guidance scale 3.5, using an independent seed range (51–100), to test whether the mid-window relative effect reproduces on held-out seeds. Result file:

`data/robustness/runs_scale3p5_seeds51_100_lsun.csv` (250 rows)

The original notebook also computed FID; that computation was excluded from this release because n=50 samples per condition is too small to produce an informative FID confidence interval. Only the classifier-loss generation results used in the robustness analysis are included here.

### Sliding-window experiment

A constant-width 250-timestep window scanned across `[0, 1000)` with a step size of 125, at guidance scale 3.5:

| Condition | t_start | t_end |
|---|---:|---:|
| slide_0 | 0 | 250 |
| slide_1 | 125 | 375 |
| slide_2 | 250 | 500 |
| slide_3 | 375 | 625 |
| slide_4 | 500 | 750 |
| slide_5 | 625 | 875 |
| slide_6 | 750 | 1000 |

Together with the shared `baseline` and `full` reference conditions, this gives 9 conditions and 450 rows total in:

`data/sliding_window/runs_sliding_window_lsun.csv`

## Data format

Every CSV in `data/` uses the same 14-column schema:

```
run_id, condition, guidance_window, t_start, t_end, guidance_scale,
seed, n_generated, classifier_mean_confidence, classifier_mean_loss,
runtime_seconds, artifact_path, timestamp, kernel_version
```

`classifier_mean_loss` and `classifier_mean_confidence` are single-sample values (n=1 generated image per seed per condition), computed at t=0 by passing the generated image through the frozen classifier chain. `kernel_version` records the generation environment's kernel version for provenance and is not used in any reported statistic. Per-experiment condition sets and expected row counts are detailed above.

## Environment

```
pip install -r requirements.txt
```

Generation notebooks require a CUDA-capable GPU; the analysis script (`scripts/stats_analysis.py`) only requires the CSV outputs and runs on CPU.

## Reproducibility

The included CSV files are sufficient to reproduce every statistical result and figure reported in the paper without rerunning image generation: run `scripts/stats_analysis.py` against `data/multi_scale/` to recover Table 1, and adapt the same comparisons to `data/sliding_window/` and `data/robustness/` for the sliding-window and independent-replication results.

Rerunning generation from scratch requires the three notebooks in `notebooks/` plus the model and classifier checkpoints referenced in `NOTEBOOKS.md` and in the paper's reproducibility appendix.

## Anonymous review

This copy of the repository is prepared for anonymous peer review; author-identifying information has been removed from filenames, code comments, and this README. It is intended to be accessed through the anonymized mirror linked in the paper, not through a direct GitHub URL.

## License

Released under the MIT License (see `LICENSE`). Third-party assets used to *generate* this data (diffusion model checkpoint, feature extractor, minority classifier) are not redistributed here and remain under their original licenses; see the paper's reproducibility appendix for details.
