# data/sliding_window/

**[ADD YOUR FILE HERE]** — not included in this skeleton, add your real
CSV exported from the `wmg-sliding-window` Kaggle kernel.

## Expected file
```
runs_sliding_window_lsun.csv
```
450 rows (9 conditions x 50 seeds): baseline, full, slide_0 ... slide_6.
Scale fixed at s=3.5. Same column schema as data/multi_scale/README.md,
with `condition` additionally taking values `slide_0` through `slide_6`
(window bounds: slide_i = [i*125, i*125+250), i=0..6).
