"""Paper 1 Figures 2 and 4 with cleaned data (English). Run from feynman/ with the repo venv:  ../.venv_hABM/bin/python paper_figs/make_figures_clean.py
Reads stored results only (no refits). Output: paper_figs/v3_clean/Fig2_gain_by_mode_clean.png, Fig4_theta_profile_clean.png (dpi 200)."""
import json, os, re
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); F = os.path.join(H, ".."); OUT = os.path.join(H, "v3_clean"); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
C1, C2, C3, GR = "#1f6f8b", "#d1495b", "#edae49", "#8d99a6"
L = lambda p: json.load(open(os.path.join(F, p)))
def tri(d): return (d["gain"], d["CI95"][0], d["CI95"][1])

# ---------------------------------------------------------------- Fig 2 data
MODES = ["All", "Walk", "Bike", "Car"]
def pack(k1, mp):   # mp: label -> key in k1
    return {m: tri(k1[mp[m]]) for m in MODES}
D = {}   # D[city][variant] = (K1 by mode, PI-SP all)
# all data
a1 = L("gran_concepcion/res_k1_amended.json")["A1"]
conc_all = pack(a1["K1"], {"All": "all", "Walk": "walk", "Bike": "bike", "Car": "car"}); conc_all_sp = tri(a1["PI_minus_SP"])
tcb = L("twin_cities/res_tc_bounded.json")["comparisons"]
tc_all = {"All": tri(tcb["K1 joint PI - bounded SPpen"]), "Walk": tri(tcb["K1 walk PI - bounded SPpen"]), "Bike": tri(tcb["K1 bike PI - bounded SPpen"]), "Car": tri(tcb["K1 car PI - bounded SPpen"])}; tc_all_sp = tri(tcb["PI - SP (joint)"])
sc = L("seattle/res_e2c.json")["comparisons"]
sea_all = {"All": tri(sc["K1 nested PI - nested SPpen"]), "Walk": tri(sc["K1 [walk test trips only]"]), "Bike": tri(sc["K1 [bike test trips only]"]), "Car": tri(sc["K1 [car test trips only]"])}
sea_pisp = L("barrido/MULTIVERSE_K1.json")["Seattle"]["gains"]["nested"]["PI-SP"]; sea_all_sp = (sea_pisp, np.nan, np.nan)   # point only (no per-trip data stored)
D["Greater Concepción (2015)"] = {"all data": (conc_all, conc_all_sp)}; D["Twin Cities (2023)"] = {"all data": (tc_all, tc_all_sp)}; D["Seattle (2017–2025)"] = {"all data": (sea_all, sea_all_sp)}
def cleaned(city_json, rule):
    d = L(city_json)
    k = d["K1_PI_minus_SPpen"] if "K1_PI_minus_SPpen" in d else d["K1_PIorig"]
    p = d["PI_minus_SP"]; p = p["all"] if "all" in p else p
    return pack(k, {"All": "all", "Walk": "walk", "Bike": "bike", "Car": "car"}), tri(p)
D["Greater Concepción (2015)"]["strict"] = cleaned("barrido/res_refit_no_implausible.json", "strict"); D["Greater Concepción (2015)"]["lenient"] = cleaned("barrido/res_refit_clean_conc_lenient.json", "lenient")
for city, key in (("tc", "Twin Cities (2023)"), ("seattle", "Seattle (2017–2025)")):
    for r in ("strict", "lenient"): D[key][r] = cleaned(f"barrido/res_refit_clean_{city}_{r}.json", r)
VAR = {"all data": ("o", 1.0, "all data"), "strict": ("s", 0.7, "cleaned, strict rule"), "lenient": ("^", 0.45, "cleaned, lenient rule")}
CITY_C = {"Greater Concepción (2015)": C1, "Twin Cities (2023)": C2, "Seattle (2017–2025)": C3}

fig, ax = plt.subplots(1, 4, figsize=(15.5, 4.3), gridspec_kw={"width_ratios": [1, 1, 1, 0.9]})
XL = (-0.075, 0.075); rows = ["Walk", "Bike", "Car", "All"]; ypos = {"Walk": 4.9, "Bike": 3.6, "Car": 2.3, "All": 1.0}; off = {"all data": 0.26, "strict": 0.0, "lenient": -0.26}
for a, (city, vv) in zip(ax[:3], D.items()):
    col = CITY_C[city]
    for var, (K, SPm) in vv.items():
        mk, al, _ = VAR[var]
        for r in rows:
            v, lo, hi = K[r]; y = ypos[r] + off[var]
            if v > XL[1] or v < XL[0]:
                a.annotate(f"{r.lower()} off scale\n(panel d)", xy=(XL[1] - 0.002, y), xytext=(XL[1] - 0.05, y + 0.04), fontsize=6.5, color=col, alpha=al, ha="center", va="center", arrowprops=dict(arrowstyle="->", color=col, alpha=al)) if var == "strict" else None; continue
            a.plot([max(lo, XL[0]), min(hi, XL[1])], [y, y], c=col, lw=2, alpha=al); a.plot(v, y, mk, c=col, alpha=al, ms=5.5)
        v, lo, hi = SPm; y = -0.9 + off[var]   # bottom row: PI - plain SP (joint)
        a.plot(v if XL[0] <= v <= XL[1] else np.nan, y, mk, mfc="white", mec=col, alpha=max(al, .55), ms=5.5, mew=1.4)
        if np.isfinite(lo): a.plot([max(lo, XL[0]), min(hi, XL[1])], [y, y], c=col, lw=1.4, ls="--", alpha=max(al, .55))
        if v > XL[1]: a.annotate(f"{v:+.3f}\n→", xy=(XL[1] - 0.002, y), fontsize=6.5, color=col, ha="right", va="center")
    a.axvline(0, c="k", lw=.7); a.set_xlim(*XL); a.set_ylim(-1.6, 5.7); a.set_xticks([-0.06, -0.03, 0, 0.03, 0.06])
    a.set_yticks([ypos[r] for r in rows] + [-0.9]); a.set_yticklabels(["Walk", "Bike", "Car", "All", "All\n(vs plain SP)"] if a is ax[0] else [])
    a.axhline(0.25, c=GR, lw=.5, ls=":"); a.set_title(city, fontsize=10); a.set_xlabel("Path integral − comparator\n(held-out log-lik gain per trip)")
# panel d: walking K1 on a wide scale
a = ax[3]; ys = {"Greater Concepción (2015)": 2.6, "Twin Cities (2023)": 1.3, "Seattle (2017–2025)": 0.0}
for city, vv in D.items():
    for var in ("all data", "strict", "lenient"):
        mk, al, _ = VAR[var]; v, lo, hi = vv[var][0]["Walk"]; y = ys[city] + off[var]; col = CITY_C[city]
        a.plot([lo, hi], [y, y], c=col, lw=2, alpha=al); a.plot(v, y, mk, c=col, alpha=al, ms=5.5)
a.axvline(0, c="k", lw=.7); a.set_yticks(list(ys.values())); a.set_yticklabels(["Concepción", "Twin Cities", "Seattle"]); a.set_ylim(-0.7, 3.3)
a.set_title("Walking only (wide scale)", fontsize=10); a.set_xlabel("PI − penalised SP\n(log-lik gain per trip)")
for var, (mk, al, lab) in VAR.items(): ax[0].plot([], [], mk, c="k", alpha=al, label=lab, ms=5.5)
ax[0].plot([], [], "o", mfc="white", mec="k", label="PI − plain SP (open, dashed CI)", ms=5.5); ax[0].legend(fontsize=6.8, loc="lower left", frameon=False, bbox_to_anchor=(0.0, 0.0)) if False else None
fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.05))
fig.text(.5, -0.12, "Cleaned = walking trips with implausible implied speed dropped from fit and test (strict: >7 or <1 km/h by graph distance; lenient: >12 or <0.5 km/h by reported distance). Twin Cities 'all data' uses the bounded per-crossing rival (≤1 km). "
         "Seattle all-data PI − plain SP has no interval (not stored). Intervals: 95% bootstrap over origin zones.", ha="center", fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "Fig2_gain_by_mode_clean.png"), dpi=200, bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- Fig 4: walking theta profile, Concepción, fit half
e2 = L("gran_concepcion/res_eod_e2.json")["stage1_profiles"]["walk"]; th_new = L("barrido/res_k1_theta_conc.json")["stage1"]["walk"]["new"]
prof_all = {float(k.split("_")[1]): v for k, v in e2.items() if k.startswith("pi_")}; prof_all.update({float(k): v["ll_fit"] for k, v in th_new.items()}); sp_all = e2["sp_None"]
log = open(os.path.join(F, "barrido", "log_refit_B.txt")).read(); prof_s = {}
for m in re.finditer(r"\[a pie\] \('pi', ([0-9.]+)\) fit=(-?[0-9.]+)", log): prof_s[float(m.group(1))] = float(m.group(2))
sp_s = float(re.search(r"\[a pie\] \('sp', None\) fit=(-?[0-9.]+)", log).group(1))
pl = L("barrido/profile_walk_conc.json"); prof_l = {float(k.split("_")[1]): v["lenient"]["ll_fit"] for k, v in pl.items() if k.startswith("pi_")}; sp_l = pl["sp_None"]["lenient"]["ll_fit"]
S = [("all data (4,456 fit trips)", prof_all, sp_all, C1, "o"), ("cleaned, strict (3,396)", prof_s, sp_s, C2, "s"), ("cleaned, lenient (4,090)", prof_l, sp_l, C3, "^")]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for nm, p, sp, col, mk in S:
    th = np.array(sorted(p)); y = np.array([p[t] for t in th]); i = int(np.argmax(y))
    ax[0].semilogx(th, y, mk + "-", c=col, ms=4, label=nm); ax[0].plot(th[i], y[i], "*", c=col, ms=14, mec="k", mew=.6, zorder=5); ax[0].axhline(sp, c=col, ls=":", lw=1)
    ax[1].semilogx(th, y - sp, mk + "-", c=col, ms=4); ax[1].plot(th[i], y[i] - sp, "*", c=col, ms=14, mec="k", mew=.6, zorder=5)
    print(nm, "max at theta", th[i], "ll", round(y[i], 4), "SP", round(sp, 4))
ax[1].axhline(0, c="k", lw=.7); ax[0].set_ylabel("Fit-sample log-lik per trip (best β)"); ax[1].set_ylabel("Path integral − shortest path\n(fit-sample log-lik per trip)")
for a in ax: a.set_xlabel("θ (1/km)")
ax[0].set_title("Walking, Concepción: profile in θ", fontsize=10); ax[1].set_title("Relative to shortest path (θ→∞)", fontsize=10)
ax[0].legend(fontsize=7, loc="center left"); ax[0].text(0.02, 0.10, "dotted: shortest path (θ→∞); stars: maximum", transform=ax[0].transAxes, ha="left", fontsize=7)
ax[1].annotate("cleaned: maximum at θ = 256\n(edge of the grid)", xy=(256, 0.004), xytext=(9, -0.052), fontsize=7.5, arrowprops=dict(arrowstyle="->", color="k", lw=.7))
ax[1].annotate("all data: maximum at θ = 1/16\n(lower edge of the grid)", xy=(0.0625, 0.0705), xytext=(0.12, 0.015), fontsize=7.5, arrowprops=dict(arrowstyle="->", color="k", lw=.7))
fig.tight_layout(); fig.savefig(os.path.join(OUT, "Fig4_theta_profile_clean.png"), dpi=200, bbox_inches="tight"); plt.close(fig)
