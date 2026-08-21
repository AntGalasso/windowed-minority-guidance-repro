# data/multi_scale/

**[ADD YOUR FILES HERE]** — not included in this skeleton, add your real
CSVs exported from the `windowed-minority-guidance-extended` Kaggle kernel.

## Expected files (6 total, one per guidance scale)
```
runs_scale0p5_lsun_bedroom.csv
runs_scale1p0_lsun_bedroom.csv
runs_scale2p0_lsun_bedroom.csv
runs_scale3p5_lsun_bedroom.csv
runs_scale5p0_lsun_bedroom.csv
runs_scale7p0_lsun_bedroom.csv
```
250 rows each (50 seeds x 5 conditions).

## Schema (one row per run)
```
run_id | condition | guidance_window | t_start | t_end | guidance_scale | seed |
num_generated | classifier_mean_confidence | classifier_mean_loss |
runtime_seconds | artifact_path | timestamp
```
`condition` in `{baseline, minority-early, minority-mid, minority-late, minority-full}`.
`classifier_mean_loss` / `classifier_mean_confidence` are single-sample values (n=1 image per seed per condition), computed at t=0 by passing the generated image through the frozen classifier chain.
