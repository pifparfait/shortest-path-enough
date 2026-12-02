"""Paper v2 figures (English). Run from feynman/: python3 paper_figs/make_figures.py
Reads result JSON/NPZ from the project; hard-coded values are marked HARD and cite the report."""
import json, os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
C1, C2, C3, GR = "#1f6f8b", "#d1495b", "#edae49", "#8d99a6"
L = lambda p: json.load(open(p))

# Fig 1: K1 by mode, two cities
cn = L("gran_concepcion/res_eod_e2_am1.json")["comparisons"] if os.path.exists("gran_concepcion/res_eod_e2_am1.json") else None
tc = L("twin_cities/res_e2b.json")["comparisons"]
# Concepcion values HARD from E2_RESULTADOS.md (overall .030 [.018,.041]; walk .039; car .022; bike .030); per-mode CIs not tabulated
con = {"All": (0.030, 0.018, 0.041), "Walk": (0.039, None, None), "Bike": (0.030, None, None), "Car": (0.022, None, None)}
g = lambda k: (tc[k]["gain"], *tc[k]["CI95"])
tcd = {"All": g("K1 nested PI - nested SPpen"), "Walk": g("K1 [walk test trips only]"), "Bike": g("K1 [bike test trips only]"), "Car": g("K1 [car test trips only]")}
sc = L("seattle/res_e2c.json")["comparisons"]
sg = lambda k: (sc[k]["gain"], *sc[k]["CI95"])
sed = {"All": sg("K1 nested PI - nested SPpen"), "Walk": sg("K1 [walk test trips only]"), "Bike": sg("K1 [bike test trips only]"), "Car": sg("K1 [car test trips only]")}
fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.6), sharey=True)
for a, (nm, d, col) in zip(ax, [("Greater Concepción (2015)", con, C1), ("Twin Cities (2023)", tcd, C2), ("Seattle (2017–2025)", sed, C3)]):
    ks = list(d); y = np.arange(len(ks))[::-1]
    for yi, k in zip(y, ks):
        v, lo, hi = d[k]
        if v > 0.06: continue
        a.plot(v, yi, "o", c=col)
        if lo is not None: a.plot([lo, hi], [yi, yi], c=col, lw=2)
    a.axvline(0, c="k", lw=.7); a.set_yticks(y); a.set_yticklabels(ks); a.set_title(nm, fontsize=10)
    a.set_xlabel("Path integral − penalised shortest path\n(held-out log-lik gain per trip)")
ax[0].set_xlim(-0.06, 0.06); ax[1].set_xlim(-0.06, 0.06)
ax[2].set_xlim(-0.06, 0.06)
ax[2].annotate("walk: +0.103 [0.081, 0.122]\n(off scale)", xy=(0.058, 2), xytext=(0.0, 2.35), fontsize=7.5, arrowprops=dict(arrowstyle="->", color=C3), va="center")
ax[1].annotate("walk: +0.310 [0.278, 0.339]\n(off scale)", xy=(0.058, 2), xytext=(0.0, 2.35), fontsize=7.5, arrowprops=dict(arrowstyle="->", color=C2), va="center")
fig.text(.5, -.02, "Concepción per-mode intervals not tabulated. Twin Cities walk gain reflects a weak penalised rival (see text). Intervals: bootstrap over origin zones.", ha="center", fontsize=7.5)
fig.tight_layout(); fig.savefig(f"{OUT}/fig1_k1_by_mode.png", bbox_inches="tight"); plt.close(fig)

# Fig 2: gain by trip distance (walk, Concepción)
e7 = L("gran_concepcion/res_e7_mecanismo_pie.json")
dist = e7["SP+logdeg"]["distance"]
fig, ax = plt.subplots(figsize=(5.5, 3.6))
ks = list(dist); x = np.arange(len(ks))
v = [dist[k]["gain"] for k in ks]; lo = [dist[k]["CI95"][0] for k in ks]; hi = [dist[k]["CI95"][1] for k in ks]
ax.bar(x, v, color=[C1 if a > 0 else GR for a in v]); ax.errorbar(x, v, yerr=[np.array(v) - lo, np.array(hi) - v], fmt="none", c="k", lw=1)
ax.axhline(0, c="k", lw=.7); ax.set_xticks(x); ax.set_xticklabels([f"{k}\n(n={dist[k]['trips']})" for k in ks], fontsize=8)
ax.set_ylabel("Path integral − penalised SP\n(log-lik gain per trip)"); ax.set_title("Walking, Concepción: gain by trip length", fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/fig2_gain_by_distance.png"); plt.close(fig)

# Fig 3: heterogeneity (Bluebikes)
H = L("codigo/bluebikes/res_heterogeneity.json")["groups"]
names, gains, los, his, bg, bp = [], [], [], [], [], []
for gname, gv in H.items():
    m = gv["models"]; key = "PI + road type" if "PI + road type" in m else list(m)[-1]
    d = m[key]; names.append(gname); gains.append(d["group_minus_pooled"]["gain"]); los.append(d["group_minus_pooled"]["CI95"][0]); his.append(d["group_minus_pooled"]["CI95"][1])
    bg.append(d["group_params"]["beta"]); bp.append(d["pooled_params"]["beta"])
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4)); x = np.arange(len(names))
ax[0].bar(x, gains, color=C1); ax[0].errorbar(x, gains, yerr=[np.array(gains) - los, np.array(his) - gains], fmt="none", c="k", lw=1)
ax[0].axhline(0.0058, c=C2, ls="--", lw=1); ax[0].text(len(names) - .5, 0.0065, "typical path-sum gain (~0.003–0.006)", ha="right", fontsize=7, c=C2)
ax[0].set_xticks(x); ax[0].set_xticklabels(names, fontsize=8); ax[0].set_ylabel("Group-specific − pooled parameters\n(log-lik gain per trip)"); ax[0].set_title("Value of own parameters by user group", fontsize=10)
ax[1].bar(x - .18, bp, .36, color=GR, label="pooled"); ax[1].bar(x + .18, bg, .36, color=C1, label="group-fitted")
ax[1].set_xticks(x); ax[1].set_xticklabels(names, fontsize=8); ax[1].set_ylabel("Distance sensitivity β"); ax[1].legend(fontsize=8); ax[1].set_title("Distance sensitivity differs by group", fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/fig3_heterogeneity.png"); plt.close(fig)

# Fig 4: theta profile
fig, ax = plt.subplots(1, 3, figsize=(11, 3.4), sharey=False)
for a, key, ttl in zip(ax, ["a_pie", "auto", None], ["Walking, Concepción", "Car, Concepción", "Bluebikes (pooled, month 0)"]):
    if key:
        z = np.load(f"barrido/res_eod_sweep_{key}.npz", allow_pickle=True); TH = z["theta"]; te = z["test"]; sp = np.nanmax(z["sp_test"])
    else:
        z = np.load("barrido/res_bluebikes_sweep.npz", allow_pickle=True); TH = z["theta"]; te = z["test0"]; sp = np.nanmax(z["sp_test0"])
    prof = np.nanmax(te, axis=1); a.semilogx(TH, prof, "o-", c=C1, ms=3, label="path integral (best β)"); a.axhline(sp, c=C2, ls=":", label="shortest path (θ→∞)")
    a.set_xlabel("θ (1/km)"); a.set_title(ttl, fontsize=10)
    a.set_ylim(min(prof.max(), sp) - .25, max(prof.max(), sp) + .03)
ax[0].set_ylabel("Held-out log-lik per trip (best β)"); ax[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(f"{OUT}/fig4_theta_profile.png"); plt.close(fig)

# Fig 5: green/water detours (HARD from rutas_verde/RESULTS.md)
rows = [("Boston bike, green (1,163 trips)", 0.03, -0.71, 0.82), ("Concepción bike, green", 0.96, 0.13, 1.75)]
fig, ax = plt.subplots(figsize=(6, 2.6))
for i, (nm, v, lo, hi) in enumerate(rows[::-1]):
    ax.plot(v, i, "o", c=C1)
    if lo is not None: ax.plot([lo, hi], [i, i], c=C1, lw=2)
ax.axvline(0, c="k", lw=.7); ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=8)
ax.set_xlabel("Green-exposure coefficient γ (utility per km)"); ax.set_title("Detours towards green space (GPS traces)", fontsize=10)
ax.text(.98, .04, "Cluster bootstrap by GPS file (2,000 replicates).\nConcepción: fails displaced-layer placebo (percentile 81).\nWalking (9 walkers) inconclusive; not shown.", transform=ax.transAxes, ha="right", fontsize=6.5)
ax.texts[-1].remove(); ax.set_ylim(-0.5, len(rows) - 0.5)
fig.tight_layout(); fig.savefig(f"{OUT}/fig5_green_detours.png", bbox_inches="tight"); plt.close(fig)

# Fig 6: LLM accuracy vs latency, two cities (Concepcion HARD from LLM_VS_FEYNMAN.md; TC from results json)
T = L("llm_costo/out/results_tc_claude-sonnet-5-5_fs30.json"); tl = T["llm"]["claude-sonnet-5-5"]
pts = [("Feynman PI", 0.00002, -2.26, C1, "o"), ("Haiku 4.5 0-shot", 3.7, -4.01, GR, "o"), ("Haiku 4.5 30-shot", 5.1, -3.48, GR, "o"),
       ("Jev 1.13 30-shot", 0.29, -3.10, C3, "o"), ("Sonnet 5.5 0-shot", 13, -3.11, C2, "o"), ("Sonnet 5.5 30-shot", 6.3, -2.23, C2, "o"),
       ("Feynman PI", T["feynman"]["PI"]["sec_per_decision"], T["feynman"]["PI"]["ll"], C1, "s"), ("Sonnet 5.5 30-shot", tl["sec_per_decision"], tl["ll"], C2, "s")]
fig, ax = plt.subplots(figsize=(6.6, 4))
for nm, t, ll, c, mk in pts:
    ax.scatter(t, ll, c=c, s=50, marker=mk, edgecolors="k" if mk == "s" else "none", linewidths=.6)
    ax.annotate(nm, (t, ll), textcoords="offset points", xytext=(6, -10 if mk == "s" else 4), fontsize=7.5)
ax.axhline(-3.40, c="k", ls=":", lw=.8); ax.text(1.2e-5, -3.37, "chance (30 options)", fontsize=7)
ax.scatter([], [], c="w", edgecolors="k", marker="o", label="Greater Concepción"); ax.scatter([], [], c="w", edgecolors="k", marker="s", label="Twin Cities"); ax.legend(fontsize=7.5, loc="lower left")
ax.set_xscale("log"); ax.set_xlabel("Seconds per decision (log scale)"); ax.set_ylabel("Held-out log-lik per trip")
ax.set_title("Calibrated sum-over-routes rule vs LLM decision engines", fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/fig6_llm_cost.png"); plt.close(fig)

# Fig 7: route-choice (HARD from rutas/RESULTADOS.md): PI - SP+detour, log-lik per step
rc = [("Concepción walk (35)", -0.023, -0.152, 0.080), ("Concepción bike (196)", -0.031, -0.066, 0.007), ("Concepción car (83)", -0.073, -0.105, -0.035), ("Boston bike (1,296)", -0.062, -0.097, -0.034)]
fig, ax = plt.subplots(figsize=(6, 3))
for i, (nm, v, lo, hi) in enumerate(rc[::-1]):
    ax.plot(v, i, "o", c=C2); ax.plot([lo, hi], [i, i], c=C2, lw=2)
ax.axvline(0, c="k", lw=.7); ax.set_yticks(range(len(rc))); ax.set_yticklabels([r[0] for r in rc[::-1]], fontsize=8)
ax.set_xlabel("Path integral − shortest path with random detour\n(log-lik per step; negative = path integral worse)"); ax.set_title("Route choice: the path integral does not win", fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/fig7_route_choice.png"); plt.close(fig)
# Fig 8: E8 segment heterogeneity
E8 = L("heterogeneity_surveys/res_e8.json")["A"]["gains"]
lab = {"purpose2": "Purpose (2)", "purpose3": "Purpose (3)", "time": "Time of day", "age": "Age", "gender": "Gender", "income": "Income"}
rows = [g for g in E8 if g["imp"] == "PI" and g["var"] == "M1"]
fig, ax = plt.subplots(figsize=(7, 3.8))
y = 0; yt, yl = [], []
for city, nm, col, k1 in [("conc", "Concepción", C1, 0.030), ("tc", "Twin Cities", C2, 0.032)]:
    for g in [r for r in rows if r["city"] == city]:
        ax.plot(g["gain"], y, "o", c=col); ax.plot(g["CI95"], [y, y], c=col, lw=2); yt.append(y); yl.append(f"{nm}: {lab[g['scheme']]}"); y -= 1
    ax.plot(k1, y, "D", c=col, ms=7); yt.append(y); yl.append(f"{nm}: sum over routes (K1)"); y -= 1.5
ax.axvline(0, c="k", lw=.7); ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=7.5)
ax.set_xlabel("Held-out log-lik gain per trip"); ax.set_title("Segment-specific parameters vs summing over routes", fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/fig8_segments.png"); plt.close(fig)

# Fig 9: E9 agents at scale
E9 = L("agents_scale/res_e9.json"); Ns = sorted(int(n) for n in E9["N"])
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
dec = [E9["N"][str(n)]["decisions"]["seconds"] for n in Ns]
rt = [sum(r["seconds"] for r in E9["N"][str(n)]["routes"].values()) for n in Ns]
ax[0].loglog(Ns, dec, "o-", c=C3, label="destination + mode decisions"); ax[0].loglog(Ns, rt, "s-", c=C1, label="full routes (all modes)")
ax[0].axhline(sum(v["precompute_impedance_policy_and_exact_flows_s"] for v in E9["stages"].values()), c=GR, ls="--", label="one-off precomputation")
ax[0].set_xlabel("Number of agents N"); ax[0].set_ylabel("Seconds (one laptop core)"); ax[0].legend(fontsize=7); ax[0].set_title("Run time", fontsize=10)
for key, nm, col, mk in [("dest", "destination shares", C3, "o"), ("walk", "walk link flows", C1, "s"), ("car", "car link flows", C2, "^")]:
    v = [E9["N"][str(n)]["decisions"]["destination_share"]["nrmse"] if key == "dest" else E9["N"][str(n)]["routes"][key]["link_flows"]["nrmse"] for n in Ns]
    ax[1].loglog(Ns, v, marker=mk, c=col, label=nm)
ref = np.array(Ns, float); ax[1].loglog(ref, 0.25 * np.sqrt(1e4 / ref), "k:", lw=1, label="∝ 1/√N")
ax[1].set_xlabel("Number of agents N"); ax[1].set_ylabel("Relative RMSE vs exact expectation"); ax[1].legend(fontsize=7); ax[1].set_title("Agents converge to the exact solution", fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/fig9_agents_scale.png"); plt.close(fig)
print("ok", sorted(os.listdir(OUT)))

# Fig S1: theta profile by purpose (E8 part B)
B = L("heterogeneity_surveys/res_e8.json")["B"]
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.5))
for a, key, ttl in zip(ax, ["conc_a_pie", "conc_auto"], ["Walking, Concepción", "Car, Concepción"]):
    TH = np.array(B[key]["theta_grid"])
    for seg, col, nm in [("pool", "k", "all trips"), ("work/study", C1, "work and study"), ("other", C2, "other purposes")]:
        p = np.array(B[key][seg]["profile_train"], float); n = B[key]["n_train"][seg]
        a.semilogx(TH[:len(p)], (p - np.nanmax(p)) * n, "-", c=col, lw=1.6 if seg != "pool" else 1, label=nm)
    a.axhline(-1.92, c=GR, ls=":", lw=1); a.set_ylim(-40, 2); a.set_xlabel("θ (1/km)"); a.set_title(ttl, fontsize=10)
ax[0].set_ylabel("Profile log-lik (fit), relative to max"); ax[0].legend(fontsize=7.5)
ax[1].text(0.02, -1.5, "95% LR band", fontsize=7, color=GR)
fig.tight_layout(); fig.savefig(f"{OUT}/figS1_theta_by_purpose.png"); plt.close(fig)
print("S1 ok")
