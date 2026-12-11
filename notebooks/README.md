# notebooks/

The three Kaggle notebooks that generated the data in `../data/`
(catalog with Kaggle links, GPU and runtime in `../NOTEBOOKS.md`):

| Notebook | Produces |
|---|---|
| `windowed-minority-guidance-extended.ipynb` | `data/multi_scale/` (six-scale sweep, seeds 1-50) |
| `wmg-fid-sweep.ipynb` | `data/robustness/` (scale 3.5, independent seeds 51-100) |
| `wmg-sliding-window.ipynb` | `data/sliding_window/` (250-step window scanned in steps of 125) |

They require a CUDA-capable GPU plus the model and classifier checkpoints
described in the paper's reproducibility appendix. The analysis and figure
scripts in `../scripts/` do not need them: they run on the released CSVs.
