# Windowed Minority Guidance — Reproducibility Repository

Code, experimental data, and analysis scripts for:

> **Windowed Minority Guidance: Timestep-Localized Effects in Diffusion Denoising Dynamics**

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
│   ├── stats_analysis.py
│   └── make_figures.py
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
- `scripts/stats_analysis.py` — every statistic in the paper's appendix tables, from the released CSVs: Δrel and absolute-reduction paired-seed bootstrap CIs, Wilcoxon signed-rank tests with signed rank-biserial effect sizes, the Bonferroni (α/7 per scale, α/42 overall) and Holm analyses, the sliding-window tests, the seeds 51–100 replication and the sample-size subsets.
- `scripts/make_figures.py` — regenerates the two figures (Δrel by guidance scale; sliding-window scan) into `figures/`.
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

Every CSV in `data/` uses the same 13-column schema:

```
run_id, condition, guidance_window, t_start, t_end, guidance_scale,
seed, n_generated, classifier_mean_confidence, classifier_mean_loss,
runtime_seconds, artifact_path, timestamp
```

`classifier_mean_loss` and `classifier_mean_confidence` are single-sample values (n=1 generated image per seed per condition), computed at t=0 by passing the generated image through the frozen classifier chain. `data/multi_scale/runs_scale3.5_lsun_bedroom.csv` additionally has a trailing `kernel_version` column (provenance only, not used in any reported statistic). Per-experiment condition sets and expected row counts are detailed above.

## Environment

```
pip install -r requirements.txt
```

Generation notebooks require a CUDA-capable GPU; the analysis and figure scripts (`scripts/stats_analysis.py`, `scripts/make_figures.py`) only require the CSV outputs and run on CPU.

## Reproducibility

The included CSV files are sufficient to reproduce every statistical result and figure reported in the paper without rerunning image generation. From the repository root:

```
python scripts/stats_analysis.py > stats_output.txt   # all appendix tables, printed
python scripts/make_figures.py                        # writes figures/*.pdf and *.png
```

`stats_analysis.py` is deterministic (fixed bootstrap seed, 10,000 resamples). Bootstrap intervals resample seeds with replacement, jointly across conditions, so the pairing between conditions is preserved. Rank-biserial correlations are signed, `(W+ − W−) / (n(n+1)/2)` for the difference first-minus-second named condition, with zero differences split between both ranks (`zero_method="zsplit"`).

Rerunning generation from scratch requires the three notebooks in `notebooks/` plus the model and classifier checkpoints referenced in `NOTEBOOKS.md` and in the paper's reproducibility appendix.

## License

Released under the MIT License (see `LICENSE`). Third-party assets used to *generate* this data (diffusion model checkpoint, feature extractor, minority classifier) are not redistributed here and remain under their original licenses; see the paper's reproducibility appendix for details.
