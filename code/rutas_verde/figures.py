"""figures.py - all figures in English. Reads results/*.json (and recomputes Test B arrays for the binned plot)."""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import City, RUNS, LABEL  # noqa: E402
import testB as TB  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = lambda f: json.load(open(os.path.join(HERE, "results", f)))
plt.rcParams.update({"font.size": 6.5, "axes.spines.top": False, "axes.spines.right": False})
C1, C2, GREY = "#1b7837", "#762a83", "#777777"
NAME = {"commute": "commute-type", "commute_no_charles": "commute-type, excl. Charles corridor", "charles_only": "Charles corridor only", "recreation": "recreation-like (sinuous)"}


def _ci(ax, ci, y, pt, col, lo, hi, lw=1.6, ms=4):
    """Draw CI clipped to [lo, hi] with arrowheads where it continues beyond the axis."""
    l, h = max(ci[0], lo), min(ci[1], hi)
    ax.plot([l, h], [y, y], color=col, lw=lw, solid_capstyle="butt")
    if ci[0] < lo: ax.plot(lo, y, "<", color=col, ms=4, clip_on=False)
    if ci[1] > hi: ax.plot(hi, y, ">", color=col, ms=4, clip_on=False)
    if pt is not None and lo <= pt <= hi: ax.plot(pt, y, "o", color=col, ms=ms)


def _gamma_fig(rows, fname, title):
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 1.9 + 0.55 * len(rows)), gridspec_kw={"width_ratios": [1.2, 1]})
    for k, (o, s) in enumerate(rows):
        h = o["fit"]["any_50"]; y = -k; c = h["ci_cluster"]
        for off, m, col in ((0.15, "M1", GREY), (-0.15, "M2", C1)):
            _ci(ax[0], c[f"gamma_{m}_CI"], y + off, h[m]["gamma"], col, -4, 12)
        r = h["M2"]["ratio"]
        if r is not None and c["n_blen_nonneg"] == 0:
            _ci(ax[1], c["ratio_M2_m100_CI"], y, 100 * r, C2, -150, 200)
        else:
            ax[1].text(0, y, "not defined", fontsize=6, va="center", color=GREY)
    lab = [f"{LABEL[(o['city'], o['mode'])]}\n{NAME[s]} ({o['trips']} trips, {o['fit']['any_50']['ci_cluster']['clusters']} clusters)" for o, s in rows]
    for a in ax:
        a.axvline(0, color="k", lw=0.8); a.set_yticks([-k for k in range(len(rows))]); a.set_yticklabels(lab if a is ax[0] else [], fontsize=6.5); a.tick_params(labelsize=6.5)
        a.set_ylim(-len(rows) + 0.5, 0.6)
    ax[0].set_xlim(-4, 12); ax[0].set_xlabel("γ: utility per km near green/water/coast\n(95% cluster CI; arrow = beyond axis)", fontsize=6.5)
    ax[1].set_xlim(-150, 200); ax[1].set_xlabel("Extra route (m) accepted per 100 m\nmore exposure (M2, joint γ/β bootstrap)", fontsize=6.5)
    h1 = plt.Line2D([], [], marker="o", color=GREY, lw=1.6, label="M1: no road-type control")
    h2 = plt.Line2D([], [], marker="o", color=C1, lw=1.6, label="M2: with road-type controls")
    fig.legend(handles=[h1, h2], loc="upper center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.91))
    fig.suptitle(title, fontsize=8, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.84)); fig.savefig(os.path.join(HERE, fname), dpi=300); plt.close(fig)


def fig_gamma():
    A = {(o["city"], o["mode"], o["sample"]): o for o in R("testA.json") if "fit" in o}
    keys = [("boston", "bike", "commute"), ("boston", "bike", "commute_no_charles"), ("concepcion", "bike", "commute"), ("concepcion", "walk", "commute")]
    _gamma_fig([(A[k], k[2]) for k in keys], "fig_gamma.png", "Test A: do people accept longer routes to pass green areas, water and coast?\n(commute-type trips; Concepción walking = 9 clusters, inconclusive by protocol)")
    keys = [("boston", "bike", "charles_only"), ("boston", "bike", "recreation")]
    _gamma_fig([(A[k], k[2]) for k in keys], "fig_gamma_appendix.png", "Appendix: samples with little identifying variation (Charles corridor, sinuous trips)")


def fig_variants():
    A = [o for o in R("testA.json") if "fit" in o and o["sample"] in ("commute", "commute_no_charles")]
    vs = ["any_25", "any_50", "any_100", "green_50", "blue_50", "any_50_share"]
    nm = {"any_25": "any, 25 m", "any_50": "any, 50 m (main)", "any_100": "any, 100 m", "green_50": "green only, 50 m", "blue_50": "water+coast only, 50 m", "any_50_share": "any, share of route, 50 m"}
    fig, axs = plt.subplots(1, len(A), figsize=(7.2, 2.9), sharey=True)
    for ax, o in zip(np.atleast_1d(axs), A):
        for k, v in enumerate(vs):
            h = o["fit"][v]; ci = h["ci_cluster"]["gamma_M2_CI"]
            ax.plot(ci, [-k] * 2, color=C1, lw=2); ax.plot(h["M2"]["gamma"], -k, "o", color=C1)
        ax.axvline(0, color="k", lw=0.8); ax.set_title(f"{LABEL[(o['city'], o['mode'])]}\n{NAME[o['sample']].replace(', excl. Charles corridor', ', no Charles')}", fontsize=6.5)
        ax.set_xlabel("γ, M2 (95% cluster CI)", fontsize=6.5); ax.tick_params(labelsize=6.5)
    np.atleast_1d(axs)[0].set_yticks([-k for k in range(len(vs))]); np.atleast_1d(axs)[0].set_yticklabels([nm[v] for v in vs])
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_variants.png"), dpi=300); plt.close(fig)


def fig_placebo():
    P = R("placebos.json"); A = {(o["city"], o["mode"], o["sample"]): o for o in R("testA.json") if "fit" in o}
    panels = [(p["city"], p["mode"], s) for p in P for s in p["random_A"]]
    fig, axs = plt.subplots(2, len(panels), figsize=(7.2, 4.2), squeeze=False)
    for j, (c, m, s) in enumerate(panels):
        pl = [p for p in P if p["city"] == c and p["mode"] == m][0]
        for i, (kind, key) in enumerate((("shifted layer (2–5 km)", "shift_A"), ("random same-length route", "random_A"))):
            st = pl[key][f"{s}|any_50"]["gamma"] if key == "shift_A" else pl[key][s]["gamma"]
            ax = axs[i, j]
            # regenerate distribution from stored quantiles is not possible: draw a histogram from the saved raw reps
            reps = np.array(pl[key + "_raw"][f"{s}|any_50" if key == "shift_A" else s])
            if len(reps):
                ax.hist(reps, bins=25, color="#bbbbbb")
            else:
                x = np.linspace(st["placebo_q025"], st["placebo_q975"], 2); ax.plot(x, [0, 0], color="#bbbbbb")
            ax.axvline(st["real"], color=C1, lw=2, label="observed γ" if (i, j) == (0, 0) else None)
            if i == 0: ax.set_title(f"{LABEL[(c, m)].split(',')[0]}, {m}\n{NAME[s].replace(' corridor','')}", fontsize=6.5)
            ax.text(0.03, 0.95, f"percentile {st['pct']:.0f}", transform=ax.transAxes, va="top", fontsize=6.5)
            ax.set_xlabel("γ (M2)", fontsize=6.5); ax.tick_params(labelsize=6.5)
            if j == 0: ax.set_ylabel(f"{kind}\n(replicates)", fontsize=6.5)
    h = [plt.Rectangle((0, 0), 1, 1, color="#bbbbbb"), plt.Line2D([], [], color=C1, lw=2)]
    fig.legend(h, ["placebo γ distribution", "observed γ (green layer)"], loc="upper center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(os.path.join(HERE, "fig_placebo.png"), dpi=300); plt.close(fig)


def fig_testB():
    fig, ax = plt.subplots(1, 1, figsize=(7.2, 3.2))
    cs = City("boston", "bike"); net = TB.Net(cs)
    o = TB.analyze(cs, cs.frac["any_50"], net)
    G = o["_arrays"]["G"][0.10] * 1000; d = o["_arrays"]["d"] * 100
    ax.scatter(G, d, s=5, color="#bbbbbb", label="trips")
    edges = np.unique(np.quantile(G[G > 0], np.linspace(0, 1, 7)))
    ii = np.digitize(G, edges[1:-1]) + 1; ii[G == 0] = 0
    qs = [q for q in range(len(edges)) if (ii == q).any()]
    ax.plot([G[ii == q].mean() for q in qs], [d[ii == q].mean() for q in qs], "o-", color=C1, ms=3.5, lw=1.2, label="bin means")
    ax.set_ylim(-5, 100); ax.set_xlabel("Extra exposure available within +10% length (m)", fontsize=7); ax.set_ylabel("Observed detour (%)", fontsize=7); ax.tick_params(labelsize=7)
    ax.legend(frameon=False, fontsize=7)
    ax.set_title(f"Test B, Boston–Cambridge bike ({o['candidates']} candidate trips whose shortest path has <20% exposure)", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_testB.png"), dpi=300); plt.close(fig)


if __name__ == "__main__":
    fig_gamma(); fig_variants(); fig_testB()
    if os.path.exists(os.path.join(HERE, "results", "placebos.json")):
        fig_placebo()
