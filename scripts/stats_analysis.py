"""
Statistical analysis: Wilcoxon signed-rank tests, rank-biserial effect
size, and bootstrap confidence intervals on the relative effect Delta_rel.

Transcribed from the paper's Reproducibility appendix (Listing:
"Statistical analysis: Wilcoxon signed-rank tests and rank-biserial
correlation (n=50)"), generalized to loop over all six swept scales
matching the multi-scale CSV files described in data/multi_scale/README.md.

Requires: scipy, numpy
"""

import csv
import random
import glob
import os
from scipy import stats


def load_conditions(csv_path):
    data = {}
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            data.setdefault(row["condition"], {})[int(row["seed"])] = float(
                row["classifier_mean_loss"]
            )
    return data


def wilcoxon_rbc(a, b):
    diffs = [ai - bi for ai, bi in zip(a, b)]
    # zero_method='zsplit': split zero ranks equally between + and -
    W, p = stats.wilcoxon(diffs, zero_method="zsplit")
    n = len(diffs)
    r_rb = 1 - 2 * W / (n * (n + 1) / 2)  # rank-biserial, normalized to [0, 1]
    return W, p, r_rb


def bootstrap_ci_mean(values, n_resamples=10_000, seed=42):
    random.seed(seed)
    boot = sorted(
        [sum(random.choices(values, k=len(values))) / len(values) for _ in range(n_resamples)]
    )
    lo_idx = int(0.025 * n_resamples)
    hi_idx = int(0.975 * n_resamples) - 1
    return boot[lo_idx], boot[hi_idx]


ALPHA = 0.05
COMPARISON_FAMILY_SIZE = 7  # per-scale Bonferroni family (see paper Table 2 caption)
ALPHA_CORRECTED = ALPHA / COMPARISON_FAMILY_SIZE  # 0.00714


def analyze_one_scale(csv_path):
    data = load_conditions(csv_path)
    seeds = sorted(data["baseline"])
    get = lambda cond: [data[cond][s] for s in seeds]
    baseline, early, mid, late, full = (
        get(c) for c in ["baseline", "minority-early", "minority-mid", "minority-late", "minority-full"]
    )

    comparisons = [
        (mid, baseline, "mid vs. baseline"),
        (late, baseline, "late vs. baseline"),
        (early, baseline, "early vs. baseline"),
        (full, baseline, "full vs. baseline"),
        (mid, late, "mid vs. late"),
        (late, early, "late vs. early"),
        (full, mid, "full vs. mid"),
    ]

    print(f"\n=== {os.path.basename(csv_path)} ===")
    for a, b, label in comparisons:
        W, p, r_rb = wilcoxon_rbc(a, b)
        sig = "significant" if p < ALPHA_CORRECTED else "not significant"
        print(f"{label:<25} W={W:>5.0f}  p={p:.5f}  r_rb={r_rb:.3f}  ({sig} at alpha/7={ALPHA_CORRECTED:.5f})")

    baseline_mean = sum(baseline) / len(baseline)
    full_mean = sum(full) / len(full)
    mid_mean = sum(mid) / len(mid)
    delta_rel_mid = (baseline_mean - mid_mean) / (baseline_mean - full_mean)
    ci_lo, ci_hi = bootstrap_ci_mean(mid)
    print(f"mid mean loss = {mid_mean:.3f}  95% bootstrap CI = [{ci_lo:.2f}, {ci_hi:.2f}]")
    print(f"Delta_rel (mid) = {delta_rel_mid:.3f}")


if __name__ == "__main__":
    # Point this at your populated data/multi_scale/ directory.
    for path in sorted(glob.glob("data/multi_scale/runs_scale*_lsun_bedroom.csv")):
        analyze_one_scale(path)
