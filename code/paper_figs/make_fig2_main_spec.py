"""Fig 3 (file Fig2_main_spec.png), 2x2 layout at 7.2 x 5.6 in, 300 dpi, fonts 9-10.5 pt at printed size, no embedded footnote (it is in the LaTeX caption). Main specification (plain-SP walking mode term; v1 of US_WALK_SPMODE). Run from feynman/: python3 paper_figs/make_fig2_main_spec.py"""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(H, "v3_clean")
plt.rcParams.update({"font.size": 9.5, "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
C1, C2, C3, GR = "#1f6f8b", "#d1495b", "#edae49", "#8d99a6"
d = json.load(open(os.path.join(H, "..", "barrido", "us_walk_spmode.json")))
MODES = ["all", "walk", "bike", "car"]; LAB = {"all": "All", "walk": "Walk", "bike": "Bike", "car": "Car"}
PAN = [("Greater Concepción (2015)", "conc_strict", C1), ("Twin Cities (2023)", "tc_strict", C2), ("Seattle (2017–2025)", "seattle_strict", C3)]
XL = (-0.2, 0.1); ypos = {"all": 4.2, "walk": 3.0, "bike": 1.8, "car": 0.6}
SER = [("PI_minus_SP", "o", 0.28, "PI − plain SP", True), ("K1_PI_minus_SPpen", "s", 0.0, "PI − penalised SP", False), ("SPpen_minus_SP", "^", -0.28, "penalised SP − plain SP", None)]
rows = []
fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6)); ax = [axs[0, 0], axs[0, 1], axs[1, 0], axs[1, 1]]
def draw(a, v, y, col, key, mk, filled, ms):
    g, (lo, hi) = v["gain"], v["CI95"]
    if key == "SPpen_minus_SP": a.plot([lo, hi], [y, y], c=GR, lw=1.1); a.plot(g, y, mk, c=GR, ms=4); return
    a.plot([max(lo, XL[0]), min(hi, XL[1])], [y, y], c=col, lw=2 if filled else 1.6)
    a.plot(g, y, mk, c=col, mfc=col if filled else "white", mec=col, ms=ms, mew=1.4)
for a, (title, k, col) in zip(ax[:3], PAN):
    V = d[k]["variants"]["v1"]
    for key, mk, off, lab, filled in SER:
        for m in MODES:
            v = V[key][m]; y = ypos[m] + off; g, (lo, hi) = v["gain"], v["CI95"]
            if g > XL[1]:
                a.annotate(f"{g:+.2f}", xy=(XL[1] - 0.003, y), xytext=(XL[1] - 0.05, y + 0.02), fontsize=9, color=col, ha="center", va="center", arrowprops=dict(arrowstyle="->", color=col))
            else: draw(a, v, y, col, key, mk, filled, 6.5)
            rows.append((title, "strict", lab, LAB[m], g, lo, hi, v["n_test_trips"]))
    a.axvline(0, c="k", lw=.7); a.set_xlim(*XL); a.set_ylim(-0.4, 5.0); a.set_title(title, fontsize=10.5)
    a.set_xticks([-0.2, -0.1, 0, 0.1]); a.set_xlabel("Held-out log-lik gain per trip", fontsize=9)
    for y in (3.6, 2.4, 1.2): a.axhline(y, c=GR, lw=.4, ls=":")
for a_ in (ax[0], ax[1], ax[2]): a_.set_yticks([ypos[m] for m in MODES]); a_.set_yticklabels([LAB[m] for m in MODES])
# lenient panel
a = ax[3]; yl = {"Twin Cities": 1.0, "Seattle": 0.0}
for (nm, k, col) in (("Twin Cities", "tc_lenient", C2), ("Seattle", "seattle_lenient", C3)):
    v = d[k]["variants"]["v1"]["PI_minus_SP"]["all"]; y = {"Twin Cities": 4.5, "Seattle": 3.9}[nm]
    draw(a, v, y, col, "PI_minus_SP", "o", True, 6.5); a.plot([], [])
    rows.append((nm, "lenient", "PI − plain SP", "All", v["gain"], v["CI95"][0], v["CI95"][1], v["n_test_trips"]))
a.axvline(0, c="k", lw=.7); a.set_xlim(*XL); a.set_xticks([-0.2, -0.1, 0, 0.1]); a.set_title("Lenient rule (all trips)", fontsize=10.5); a.set_yticks([])
a.set_xlabel("PI − plain SP\nHeld-out log-lik gain per trip"); a.text(-0.19, 4.5, "TC", fontsize=9.5, color=C2, va="center"); a.text(-0.19, 3.9, "Sea", fontsize=9.5, color=C3, va="center")
from matplotlib.lines import Line2D
h = [Line2D([], [], marker="o", c="k", ms=6.5, label="PI − plain SP (main)"), Line2D([], [], marker="s", c="k", mfc="white", ms=6.5, label="PI − penalised SP"), Line2D([], [], marker="^", c=GR, ms=4, label="penalised SP − plain SP")]
fig.legend(handles=h, loc="lower center", ncol=3, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(os.path.join(OUT, "Fig2_main_spec.png"), dpi=300); fig.savefig(os.path.join(H, "..", "paper_latex_build", "figures", "Fig2_main_spec.png"), dpi=300)
with open(os.path.join(OUT, "FIG2_MAIN_SPEC.md"), "w") as f:
    f.write("# Fig 2 (main specification) — plotted numbers\n\nSource: barrido/us_walk_spmode.json, variant v1 (plain SP walking mode term). Gain = held-out log-lik per trip; CI = 95% bootstrap over origin zones. Script: paper_figs/make_fig2_main_spec.py\n\n| City | Rule | Comparison | Subset | Gain | CI low | CI high | n test trips |\n|---|---|---|---|---|---|---|---|\n")
    for r in rows: f.write(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]:+.4f} | {r[5]:+.4f} | {r[6]:+.4f} | {r[7]} |\n")
