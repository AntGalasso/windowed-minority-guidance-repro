"""
Statistical analysis for "Windowed Minority Guidance".

Recomputes, from the released CSVs in data/, the quantities reported in the
paper's appendix tables. Usage (from anywhere):

    python scripts/stats_analysis.py > stats_output.txt

Sections printed:
  1. Multi-scale sweep: relative effect Delta_rel with 95% paired-seed bootstrap CIs.
  2. Multi-scale sweep: absolute loss reduction with 95% paired-seed bootstrap
     CIs, and the seven per-scale Wilcoxon tests (Bonferroni alpha/7 per scale,
     and the stricter alpha/42 over all scales).
  3. Exploratory comparisons with Holm correction: Mid vs Early (one per scale)
     and slide_3 vs its two neighbours.
  4. Sliding-window experiment: Delta_rel with CIs and Wilcoxon tests against
     the baseline (Bonferroni alpha/8).
  5. Independent-seed replication (seeds 51-100, scale 3.5), including the
     difference in Mid Delta_rel between the two seed sets.
  6. Sample-size subsets (first n seeds, nested) at scale 3.5.

Definitions
  loss        classifier_mean_loss (one generated image per seed and condition)
  Delta_rel   (mean_baseline - mean_cond) / (mean_baseline - mean_full)
  abs. red.   mean_baseline - mean_cond
  bootstrap   seeds resampled with replacement, jointly across all conditions
              (paired), 10,000 resamples, percentile 95% interval, fixed seed
  Wilcoxon    scipy.stats.wilcoxon on per-seed differences (first - second
              condition), zero_method="zsplit"
  r_rb        signed rank-biserial correlation (W+ - W-) / (n(n+1)/2), with W+/W-
              the rank sums of positive/negative differences (zero ranks split
              equally). Negative means the first-named condition has the lower
              loss.

Requires: numpy, scipy
"""

import csv
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

SCALES = ["0.5", "1.0", "2.0", "3.5", "5.0", "7.0"]
COND = {
    "baseline": "baseline",
    "early": "minority-early",
    "mid": "minority-mid",
    "late": "minority-late",
    "full": "minority-full",
}
WINDOWS = ["early", "mid", "late"]

ALPHA = 0.05
FAMILY_PER_SCALE = 7                       # comparisons per scale
FAMILY_ALL_SCALES = FAMILY_PER_SCALE * len(SCALES)   # 42
N_BOOT = 10_000
BOOT_SEED = 42


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def load_conditions(csv_path):
    """Return {condition: np.array of classifier_mean_loss, ordered by seed}."""
    raw = {}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            raw.setdefault(row["condition"], {})[int(row["seed"])] = float(
                row["classifier_mean_loss"]
            )
    seeds = sorted(raw["baseline"])
    for cond, per_seed in raw.items():
        assert sorted(per_seed) == seeds, f"{csv_path}: seed mismatch in {cond}"
    return {c: np.array([v[s] for s in seeds]) for c, v in raw.items()}


def multi_scale(scale):
    return load_conditions(DATA / "multi_scale" / f"runs_scale{scale}_lsun_bedroom.csv")


def get(data, name):
    return data[COND.get(name, name)]


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------
def delta_rel(base, cond, full):
    """Relative effect; works on scalars or on vectors of resampled means."""
    return (base - cond) / (base - full)


def wilcoxon_rbc(a, b):
    """Wilcoxon signed-rank test (zsplit) and SIGNED rank-biserial correlation."""
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    ranks = stats.rankdata(np.abs(d))            # zeros are ranked too, then split
    w_plus = ranks[d > 0].sum() + 0.5 * ranks[d == 0].sum()
    w_minus = ranks[d < 0].sum() + 0.5 * ranks[d == 0].sum()
    w, p = stats.wilcoxon(d, zero_method="zsplit")
    assert abs(min(w_plus, w_minus) - w) < 1e-6   # agrees with scipy's statistic
    r_rb = (w_plus - w_minus) / (n * (n + 1) / 2)
    return w, p, r_rb


def paired_bootstrap(arrays, fn, n_boot=N_BOOT, seed=BOOT_SEED):
    """Resample seeds jointly across `arrays` ({name: 1-D array over the same
    seeds}); return fn({name: vector of resampled means})."""
    n = len(next(iter(arrays.values())))
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    return fn({k: v[idx].mean(axis=1) for k, v in arrays.items()})


def ci95(x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return lo, hi


def holm(pvals):
    """Holm step-down adjusted p-values (same order as input)."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def fmt_p(p):
    return f"{p:.2e}" if p < 1e-4 else f"{p:.5f}"


def drel_ci(data, cond):
    arr = {"b": get(data, "baseline"), "c": get(data, cond), "f": get(data, "full")}
    point = delta_rel(arr["b"].mean(), arr["c"].mean(), arr["f"].mean())
    lo, hi = ci95(paired_bootstrap(arr, lambda m: delta_rel(m["b"], m["c"], m["f"])))
    return point, lo, hi


def abs_red_ci(data, cond):
    arr = {"b": get(data, "baseline"), "c": get(data, cond)}
    point = arr["b"].mean() - arr["c"].mean()
    lo, hi = ci95(paired_bootstrap(arr, lambda m: m["b"] - m["c"]))
    return point, lo, hi


# --------------------------------------------------------------------------
# Sections
# --------------------------------------------------------------------------
def header(title):
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def section_multiscale_drel():
    header("1. Multi-scale sweep: Delta_rel, 95% paired-seed bootstrap CI (seeds 1-50)")
    print(f"{'scale':>5}  " + "  ".join(f"{w:^24}" for w in WINDOWS))
    for s in SCALES:
        d = multi_scale(s)
        cells = []
        for w in WINDOWS:
            pt, lo, hi = drel_ci(d, w)
            cells.append(f"{pt:6.3f} [{lo:6.3f}, {hi:6.3f}]")
        print(f"{s:>5}  " + "  ".join(f"{c:^24}" for c in cells))


COMPARISONS = [
    ("mid", "baseline"), ("late", "baseline"), ("early", "baseline"),
    ("full", "baseline"), ("mid", "late"), ("late", "early"), ("full", "mid"),
]


def section_multiscale_tests():
    header("2. Multi-scale sweep: absolute reduction in loss and Wilcoxon tests")
    print("Absolute reduction = mean(baseline) - mean(condition), 95% paired bootstrap CI")
    print(f"{'scale':>5}  " + "  ".join(f"{w:^26}" for w in WINDOWS + ["full"]))
    for s in SCALES:
        d = multi_scale(s)
        cells = []
        for w in WINDOWS + ["full"]:
            pt, lo, hi = abs_red_ci(d, w)
            cells.append(f"{pt:6.2f} [{lo:6.2f}, {hi:6.2f}]")
        print(f"{s:>5}  " + "  ".join(f"{c:^26}" for c in cells))

    a7 = ALPHA / FAMILY_PER_SCALE
    a42 = ALPHA / FAMILY_ALL_SCALES
    print(f"\nWilcoxon signed-rank (n=50 seeds), signed r_rb; Bonferroni alpha/{FAMILY_PER_SCALE}"
          f" = {a7:.5f} per scale, alpha/{FAMILY_ALL_SCALES} = {a42:.5f} over all scales")
    n_a7 = n_a42 = 0
    for s in SCALES:
        d = multi_scale(s)
        print(f"\n-- scale {s}")
        for a, b in COMPARISONS:
            w, p, r = wilcoxon_rbc(get(d, a), get(d, b))
            n_a7 += p < a7
            n_a42 += p < a42
            print(f"   {a + ' vs. ' + b:<20} W={w:7.1f}  p={fmt_p(p):>9}  r_rb={r:+.3f}"
                  f"  {'sig@a/7 ' if p < a7 else 'n.s.    '}{'sig@a/42' if p < a42 else ''}")
    print(f"\nSignificant: {n_a7}/{FAMILY_ALL_SCALES} at alpha/{FAMILY_PER_SCALE} (per-scale family), "
          f"{n_a42}/{FAMILY_ALL_SCALES} at alpha/{FAMILY_ALL_SCALES}")


def section_holm():
    header("3. Exploratory comparisons, Holm-adjusted")
    rows = []
    for s in SCALES:
        d = multi_scale(s)
        w, p, r = wilcoxon_rbc(get(d, "mid"), get(d, "early"))
        rows.append((f"mid vs. early, s={s}", w, p, r))
    adj = holm([r[2] for r in rows])
    print("Family A: Mid vs Early, one test per scale (m=6)")
    for (lab, w, p, r), pa in zip(rows, adj):
        print(f"   {lab:<24} W={w:7.1f}  p={fmt_p(p):>9}  p_Holm={fmt_p(pa):>9}  r_rb={r:+.3f}")

    sw = load_conditions(DATA / "sliding_window" / "runs_sliding_window_lsun.csv")
    rows = []
    for nb in ("slide_2", "slide_4"):
        w, p, r = wilcoxon_rbc(sw["slide_3"], sw[nb])
        rows.append((f"slide_3 vs. {nb}", w, p, r))
    adj = holm([r[2] for r in rows])
    print("\nFamily B: slide_3 vs its two neighbours (m=2), s=3.5")
    for (lab, w, p, r), pa in zip(rows, adj):
        print(f"   {lab:<24} W={w:7.1f}  p={fmt_p(p):>9}  p_Holm={fmt_p(pa):>9}  r_rb={r:+.3f}")


def section_sliding():
    header("4. Sliding-window experiment (s=3.5, seeds 1-50, 250-step windows, step 125)")
    sw = load_conditions(DATA / "sliding_window" / "runs_sliding_window_lsun.csv")
    slides = [f"slide_{i}" for i in range(7)]
    a8 = ALPHA / 8
    print(f"Wilcoxon vs. baseline, Bonferroni alpha/8 = {a8:.5f} (7 windows + full chain)")
    print(f"{'condition':<14}{'window':>12}   {'Delta_rel [95% CI]':<26}{'p':>10}  {'r_rb':>7}")
    best = None
    for c in slides + ["minority-full"]:
        pt, lo, hi = drel_ci(sw, c)
        _, p, r = wilcoxon_rbc(sw[c], sw["baseline"])
        win = f"[{int(c[-1]) * 125},{int(c[-1]) * 125 + 250})" if c in slides else "[0,1000)"
        print(f"{c:<14}{win:>12}   {pt:6.3f} [{lo:6.3f}, {hi:6.3f}]  {fmt_p(p):>10}  {r:+.3f}"
              f"  {'sig' if p < a8 else 'n.s.'}")
        if c in slides and (best is None or pt > best[1]):
            best = (c, pt)
    print(f"\nPeak window: {best[0]}, Delta_rel = {best[1]:.3f}")


def section_robustness():
    header("5. Independent-seed replication (s=3.5, seeds 51-100)")
    rep = load_conditions(DATA / "robustness" / "runs_scale3p5_seeds51_100_lsun.csv")
    orig = multi_scale("3.5")
    print(f"{'window':<7}{'seeds 1-50':^26}{'seeds 51-100':^26}{'difference [95% CI]':^26}")
    for w in WINDOWS:
        a = {"b": get(orig, "baseline"), "c": get(orig, w), "f": get(orig, "full")}
        b = {"b": get(rep, "baseline"), "c": get(rep, w), "f": get(rep, "full")}
        f_ = lambda m: delta_rel(m["b"], m["c"], m["f"])
        # the two seed sets are independent: resample them independently
        xa = paired_bootstrap(a, f_, seed=BOOT_SEED)
        xb = paired_bootstrap(b, f_, seed=BOOT_SEED + 1)
        pa, pb = f_({k: v.mean() for k, v in a.items()}), f_({k: v.mean() for k, v in b.items()})
        da, db = ci95(xa), ci95(xb)
        dlo, dhi = ci95(xb - xa)
        print(f"{w:<7}{pa:6.3f} [{da[0]:5.2f}, {da[1]:5.2f}]  {pb:6.3f} [{db[0]:5.2f}, {db[1]:5.2f}]  "
              f"{pb - pa:+7.3f} [{dlo:+6.3f}, {dhi:+6.3f}]")
    a7 = ALPHA / FAMILY_PER_SCALE
    print(f"\nWilcoxon tests on seeds 51-100 (alpha/{FAMILY_PER_SCALE} = {a7:.5f})")
    for a, b in COMPARISONS:
        w, p, r = wilcoxon_rbc(get(rep, a), get(rep, b))
        print(f"   {a + ' vs. ' + b:<20} W={w:7.1f}  p={fmt_p(p):>9}  r_rb={r:+.3f}  {'sig' if p < a7 else 'n.s.'}")


def section_subsets():
    header("6. Sample-size subsets (s=3.5, first n seeds of the sweep, nested)")
    d = multi_scale("3.5")
    print(f"{'n':>3}  {'Mid Delta_rel [95% CI]':<26}{'mid vs. late p':>16}  {'r_rb':>7}")
    for n in (10, 20, 30, 40, 50):
        sub = {k: v[:n] for k, v in d.items()}
        pt, lo, hi = drel_ci(sub, "mid")
        _, p, r = wilcoxon_rbc(get(sub, "mid"), get(sub, "late"))
        print(f"{n:>3}  {pt:6.3f} [{lo:6.3f}, {hi:6.3f}]  {fmt_p(p):>16}  {r:+.3f}")


if __name__ == "__main__":
    section_multiscale_drel()
    section_multiscale_tests()
    section_holm()
    section_sliding()
    section_robustness()
    section_subsets()
