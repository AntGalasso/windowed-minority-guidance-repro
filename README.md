# Windowed Minority Guidance — reproducibility repository

Code, experimental data, and analysis scripts for:

> **Windowed Minority Guidance: Timestep-Localized Effects in Diffusion Denoising Across a Six-Scale Guidance Sweep**

Submitted to the **NeurIPS 2026 Workshop on Principles of Generative Modeling (PriGM)**.

This repository contains the implementation, experimental outputs, and statistical analysis associated with the experiments described in the paper.

## Repository structure

- `data/multi_scale/` — CSV outputs from the six-scale guidance sweep.
- `data/robustness/` — CSV output from the independent-seed robustness experiment.
- `data/sliding_window/` — CSV output from the sliding-window experiment.
- `notebooks/` — available experiment-generation notebooks.
- `scripts/` — implementation and statistical analysis scripts.
- `NOTEBOOKS.md` — catalog of the notebooks and experiments.
- `requirements.txt` — Python dependencies.

## What's included

- `scripts/windowed_cond_fn.py` — the windowed classifier-guidance callback, with zero classifier gradient outside the active guidance window.
- `scripts/unet_feature_patch.py` — the patch exposing pooled 8x8 features from the feature-extractor UNet.
- `scripts/stats_analysis.py` — statistical analysis including Wilcoxon signed-rank tests, rank-biserial effect sizes, and bootstrap confidence intervals on relative changes.
- `notebooks/windowed-minority-guidance-extended.ipynb` — notebook used for the multi-scale experiment.
- `notebooks/wmg-sliding-window.ipynb` — notebook used for the sliding-window experiment.
- `data/multi_scale/` — results from the six-scale guidance sweep.
- `data/robustness/` — results from the independent-seed experiment.
- `data/sliding_window/` — results from the sliding-window experiment.

## Experiments

### Multi-scale guidance sweep

The multi-scale experiment evaluates five conditions:

- `baseline`
- `minority-early`
- `minority-mid`
- `minority-late`
- `minority-full`

across six guidance scales:

- 0.5
- 1.0
- 2.0
- 3.5
- 5.0
- 7.0

Each CSV contains 250 runs corresponding to 50 seeds across the five conditions.

The resulting files are located in `data/multi_scale/`.

### Independent-seed robustness experiment

The robustness experiment evaluates the same five conditions at guidance scale 3.5 using seeds 51–100.

The resulting data are provided in:

`data/robustness/runs_scale3p5_seeds51_100_lsun.csv`

The FID computation associated with the original experiment is not included in the repository; the provided file contains the generation results used for the robustness analysis.

### Sliding-window experiment

The sliding-window experiment uses a 250-timestep window with a step size of 125 over the interval `[0,1000)`.

The localized conditions are:

| Condition | t_start | t_end |
|---|---:|---:|
| slide_0 | 0 | 250 |
| slide_1 | 125 | 375 |
| slide_2 | 250 | 500 |
| slide_3 | 375 | 625 |
| slide_4 | 500 | 750 |
| slide_5 | 625 | 875 |
| slide_6 | 750 | 1000 |

Together with `baseline` and `full`, this gives 9 conditions and 450 runs in total.

The resulting data are provided in:

`data/sliding_window/runs_sliding_window_lsun.csv`

## Data format

The experiment CSV files use the following schema:

`run_id`, `condition`, `guidance_window`, `t_start`, `t_end`, `guidance_scale`, `seed`, `num_generated`, `classifier_mean_confidence`, `classifier_mean_loss`, `runtime_seconds`, `artifact_path`, `timestamp`

Additional details about the expected conditions and data format are provided in the README files within each `data/` subdirectory.

## Environment

Install the required Python dependencies with:

`pip install -r requirements.txt`

The diffusion experiments were run in a GPU-enabled environment. The notebooks therefore require access to a compatible GPU environment to rerun the generation experiments.

## Reproducibility

The repository provides the available experiment notebooks, generated CSV outputs, and analysis scripts used in the study.

The included CSV files allow the reported statistical analyses to be inspected without rerunning the full diffusion generation procedure.

The repository is intended to accompany the paper and provide the experimental material available for review.

## Anonymous review

This version of the repository is prepared for anonymous peer review.

Author-identifying information has been removed from the repository contents. The review version is intended to be accessed through the anonymous repository mirror.

## License

No license is currently specified for the review version of the repository.
