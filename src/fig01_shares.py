"""Figure 01: weighted outcome shares by social-media level, 2023 vs 2025, with R survey 95% CIs.

Reads outputs/r_primary/shares_fig01.csv (Rscript src/r_primary/primary_intervals.R); no CI is computed here.
Writes outputs/figures/01_mental_health_by_social_media_wave.png.  Run: python src/fig01_shares.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "outputs" / "r_primary" / "shares_fig01.csv"
OUT = ROOT / "outputs" / "figures" / "01_mental_health_by_social_media_wave.png"
COL = {2023: ("#1f77b4", "o"), 2025: ("#d62728", "s")}
TICKS = ["1\nDo not\nuse", "2\nFew\ntimes/mo", "3\n~Once\n/wk", "4\nFew\ntimes/wk", "5\n~Once\n/day",
         "6\nSeveral\n/day", "7\n~Once\n/hr", "8\n>Once\n/hr"]
PANELS = [("sad_hopeless", "Persistent Sadness/Hopelessness (Past 12 Months)"),
          ("pmh_high", "Poor Mental Health: Most of the Time / Always (Past 30 Days)")]


def main() -> None:
    sh = pd.read_csv(SRC)
    assert len(sh) == 32 and (sh.lo <= sh.pct).all() and (sh.pct <= sh.hi).all()
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11.5, "axes.labelsize": 10, "legend.fontsize": 9,
                         "figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 6.2))
    x = np.arange(1, 9)
    for ax, (out, title) in zip(axes, PANELS):
        n_rows = []
        for yr, (col, mk) in COL.items():
            s = sh[(sh.wave == yr) & (sh.outcome == out)].sort_values("level")
            assert s.level.tolist() == list(range(1, 9))
            y, n = s.pct.to_numpy(), s.n.to_numpy(int)
            big, small = np.where(n >= 100)[0].tolist(), np.where(n < 100)[0].tolist()
            ax.plot(x, y, color=col, marker=mk, markevery=big, linewidth=2.2, markersize=6, label=f"{yr} (weighted)", zorder=3)
            if small:
                ax.plot(x[small], y[small], linestyle="None", marker=mk, markersize=6.6, markerfacecolor="white",
                        markeredgecolor=col, markeredgewidth=1.8, zorder=5)
            ax.plot(x, s.pct_unweighted, color=col, linestyle="--", linewidth=1.1, alpha=0.65, label=f"{yr} (unweighted)", zorder=2)
            # asymmetric Korn-Graubard bars; x offset keeps the two waves apart
            ax.errorbar(x + (-0.06 if yr == 2023 else 0.06), y, yerr=[y - s.lo.to_numpy(), s.hi.to_numpy() - y], fmt="none",
                        ecolor=col, elinewidth=1.1, capsize=2.5, alpha=0.75, zorder=4)
            n_rows.append((f"{yr} n", col, n.tolist()))
            print(f"{yr} {out}: CI below/above share (pp) {np.round(y - s.lo, 2).tolist()} / {np.round(s.hi - y, 2).tolist()}")
        ax.set_title(title)
        ax.set_xlabel("Social Media Frequency", labelpad=50)
        ax.set_ylabel("Prevalence (%)")
        ax.set_xticks(x)
        ax.set_xticklabels(TICKS, fontsize=8.2)
        ax.set_xlim(0.45, 8.45)
        ax.set_ylim(0, 62)
        ax.grid(axis="y", linestyle=":", alpha=0.6)
        ax.legend(frameon=False, ncol=2)
        trans = ax.get_xaxis_transform()
        for i, (lbl, col, ns) in enumerate(n_rows):
            yp = -0.195 - i * 0.055
            ax.text(0.42, yp, lbl, transform=trans, ha="right", va="top", fontsize=7.6, color=col, fontweight="bold", clip_on=False)
            for xv, nv in zip(x, ns):
                ax.text(xv, yp, f"{nv}", transform=trans, ha="center", va="top", fontsize=7.6, color=col,
                        fontweight="bold" if nv < 100 else "normal", clip_on=False)
    fig.suptitle("Mental Health Outcomes Across Social Media Frequency Levels (YRBS 2023 vs 2025; Weighted, 95% CI)",
                 fontsize=12.5, fontweight="bold", y=0.985)
    fig.text(0.5, 0.012,
             "Error bars: 95% Korn-Graubard CI, R survey::svyciprop(method = \"beta\"); design svydesign(ids = ~PSU, "
             "strata = ~STRATUM, weights = ~WEIGHT, nest = TRUE) per wave,\nTaylor linearisation, each level a domain, "
             "df = #PSU - #strata in the domain. Unweighted cell n shown below x-axis; hollow marker: n < 100.",
             ha="center", va="bottom", fontsize=8.8, color="#333333", style="italic")
    fig.tight_layout(rect=[0.03, 0.07, 1, 0.94])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150)
    plt.close(fig)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
