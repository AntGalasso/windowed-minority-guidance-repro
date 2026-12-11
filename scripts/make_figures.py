"""
Regenerates the paper's two figures from the released CSVs.

    python scripts/make_figures.py

Writes to figures/ (PDF + PNG):
  fig_delta_rel_by_scale   Delta_rel of the early / mid / late windows at the
                           six guidance scales, with 95% paired-seed bootstrap
                           CIs (seeds 1-50).
  fig_sliding_window       Delta_rel of the 250-step sliding windows against
                           the window centre t (s = 3.5), with the three equal
                           thirds for reference.

Delta_rel = (baseline - condition) / (baseline - full chain) of the mean
classifier loss; 0 is the unguided baseline, 1 is guidance over the full chain.
All statistics come from stats_analysis.py, so figures and tables agree.

Requires: numpy, scipy, matplotlib
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import stats_analysis as sa  # noqa: E402

OUT = sa.ROOT / "figures"

ORANGE, BLUE, GREY, NAVY = "#D9480F", "#1F5FA8", "#7B8794", "#0F172A"
STYLE = {  # window -> (colour, marker, linestyle, filled)
    "early": (BLUE, "o", "--", False),
    "mid": (ORANGE, "D", "-", True),
    "late": (GREY, "s", ":", True),
}

plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": NAVY, "axes.labelcolor": NAVY, "xtick.color": NAVY,
    "ytick.color": NAVY, "text.color": NAVY, "pdf.fonttype": 42,
})


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote figures/{name}.pdf and .png")


def fig_scales():
    xs = [float(s) for s in sa.SCALES]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.axhline(1.0, color=NAVY, ls="--", lw=0.8)
    ax.axhline(0.0, color=NAVY, lw=0.8)
    ax.text(0.5, 1.02, "full chain = 1", fontsize=7.5, va="bottom")
    ax.text(7.0, -0.03, "baseline = 0", fontsize=7.5, ha="right", va="top")

    sig_scales = []
    for w, (colour, marker, ls, filled) in STYLE.items():
        pts, los, his = [], [], []
        for s in sa.SCALES:
            p, lo, hi = sa.drel_ci(sa.multi_scale(s), w)
            pts.append(p); los.append(p - lo); his.append(hi - p)
        ax.errorbar(xs, pts, yerr=[los, his], color=colour, marker=marker, ls=ls,
                    lw=1.6, ms=5.5, capsize=2.5, elinewidth=1,
                    mfc=colour if filled else "white", label=w.capitalize())
    for s in sa.SCALES:  # mid > late, per-scale Bonferroni family
        d = sa.multi_scale(s)
        _, p, r = sa.wilcoxon_rbc(sa.get(d, "mid"), sa.get(d, "late"))
        if p < sa.ALPHA / sa.FAMILY_PER_SCALE and r < 0:
            sig_scales.append(float(s))
    if sig_scales:
        ax.plot([min(sig_scales), max(sig_scales)], [-0.27, -0.27], color=ORANGE, lw=1.4)
        ax.text((min(sig_scales) + max(sig_scales)) / 2, -0.30,
                f"Mid > Late: significant for s ≥ {min(sig_scales):g}",
                color=ORANGE, fontsize=7.5, ha="center", va="top")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{x:g}" for x in xs])
    ax.set_xlabel("guidance scale s")
    ax.set_ylabel(r"$\Delta_{rel}$")
    ax.set_ylim(-0.42, 1.08)
    ax.set_title(r"Mid is highest at every scale  ($\Delta_{rel}$, 95% bootstrap CI)",
                 fontsize=9.5, loc="left")
    ax.legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 0.97))
    save(fig, "fig_delta_rel_by_scale")


def fig_sliding():
    sw = sa.load_conditions(sa.DATA / "sliding_window" / "runs_sliding_window_lsun.csv")
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.axvspan(333, 667, color=ORANGE, alpha=0.12, lw=0)

    cx, py, lo, hi = [], [], [], []
    for i in range(7):
        p, l, h = sa.drel_ci(sw, f"slide_{i}")
        cx.append(i * 125 + 125); py.append(p); lo.append(p - l); hi.append(h - p)
    ax.errorbar(cx, py, yerr=[lo, hi], color=NAVY, marker="o", ms=5, lw=1.4,
                capsize=2.5, elinewidth=1, label="250-step windows")
    k = max(range(7), key=lambda i: py[i])
    ax.plot(cx[k], py[k], "o", ms=11, mfc="none", mec=ORANGE, mew=1.8)
    ax.text(cx[k], py[k] - lo[k] - 0.03, f"{py[k]:.3f}", ha="center", va="top",
            fontsize=9, fontweight="bold")

    d = sa.multi_scale("3.5")  # equal thirds at the same scale
    for w, centre, marker in (("early", 167, "^"), ("mid", 500, "^"), ("late", 833, "^")):
        p, l, h = sa.drel_ci(d, w)
        colour = STYLE[w][0]
        ax.errorbar([centre], [p], yerr=[[p - l], [h - p]], color=colour, marker=marker,
                    ms=6, capsize=2.5, elinewidth=1, ls="none",
                    label="equal thirds" if w == "early" else None)
        if w == "mid":
            ax.text(centre, h + 0.03, f"{p:.3f}", color=ORANGE, fontsize=9,
                    fontweight="bold", ha="center")
    ax.set_xlim(1000, 0)  # reverse process: t = 1000 (noise) -> 0 (image)
    ax.set_xticks([1000, 667, 333, 0])
    ax.set_ylim(0, 0.85)
    ax.set_xlabel("window centre t  (reverse process, noise → image)")
    ax.set_ylabel(r"$\Delta_{rel}$")
    ax.set_title(r"Sliding scan, s = 3.5  ($\Delta_{rel}$, 95% bootstrap CI)", fontsize=9.5, loc="left")
    ax.legend(frameon=False, loc="lower left")
    save(fig, "fig_sliding_window")


if __name__ == "__main__":
    fig_scales()
    fig_sliding()
