"""analyze_e8a.py - collects res/e8a_*.pkl into res_e8a.json (gains, CIs, betas) and fig_e8_segments.png."""
import json, os, pickle, glob
import numpy as np
import e8_lib as L
HERE = os.path.dirname(os.path.abspath(__file__))
R = {}
for f in sorted(glob.glob(os.path.join(HERE, "res", "e8a_*.pkl"))):
    r = pickle.load(open(f, "rb")); R[r["spec"]] = r
K1 = {"conc": 0.030, "tc": 0.032}
out = {"gains": [], "pooled": [], "pi_minus_sppen": [], "flags": []}
EN = ("walk", "bike", "car")
for (city, sub, imp, var), r in R.items():
    hh = r["test_hh"]; lp0 = r["pooled"]["logp_test"]
    out["pooled"].append({"city": city, "subset": sub, "imp": imp, "var": var, "n_train": r["n_train"], "n_test": r["n_test"], "ll_test": float(lp0.mean()),
                          "beta": dict(zip(EN, r["pooled"]["beta"][0].tolist())), "asc": r["pooled"]["asc"][0].tolist(), "converged": r["pooled"]["converged"]})
    if not r["pooled"]["converged"] or r["pooled"]["at_bound"]: out["flags"].append([city, sub, imp, var, "pooled", r["pooled"]["converged"], r["pooled"]["at_bound"]])
    for name, sc in r["schemes"].items():
        d = sc["logp_test"] - lp0; b = L.hh_boot(d, hh)
        seg = []
        for k, nm in enumerate(sc["names"]):
            sel = sc["seg_test"] == k
            seg.append({"segment": nm, "n_train": sc["n_seg_train"][k], "n_test": sc["n_seg_test"][k], "n_test_by_mode": dict(zip(EN, sc["n_seg_mode_test"][k])),
                        "gain_in_segment": float(d[sel].mean()), "beta": dict(zip(EN, sc["beta"][k].tolist())), "asc": dict(zip(EN, sc["asc"][k].tolist())),
                        "ll_test_seg": float(sc["logp_test"][sel].mean()), "ll_test_seg_pooled": float(lp0[sel].mean()),
                        "gain_CI95": L.hh_boot(d[sel], hh[sel])["CI95"]})
        out["gains"].append({"city": city, "subset": sub, "scheme": name, "imp": imp, "var": var, "gain": b["gain"], "CI95": b["CI95"], "n_test": r["n_test"],
                             "ll_test_segment": float(sc["logp_test"].mean()), "ll_test_pooled": float(lp0.mean()), "ll_train_gain": sc["ll_train"] - r["pooled"]["ll_train"],
                             "extra_params": sc["n_params_betaasc"] - r["pooled"]["n_params_betaasc"], "converged": sc["converged"], "at_bound": sc["at_bound"], "segments": seg})
        if not sc["converged"] or sc["at_bound"]: out["flags"].append([city, sub, imp, var, name, sc["converged"], sc["at_bound"]])
# PI - SPpen, pooled and segment-specific, same model, same test trips (full subset)
for city in ("conc", "tc"):
    for var in ("M1", "M2"):
        a, b = R.get((city, "full", "PI", var)), R.get((city, "full", "SPpen", var))
        if not (a and b): continue
        e = {"city": city, "var": var, "K1_E2_nested": K1[city]}
        d = a["pooled"]["logp_test"] - b["pooled"]["logp_test"]; e["pooled"] = L.hh_boot(d, a["test_hh"])
        for name in a["schemes"]:
            if name in b["schemes"]:
                d = a["schemes"][name]["logp_test"] - b["schemes"][name]["logp_test"]; e[f"segment-specific [{name}]"] = L.hh_boot(d, a["test_hh"])
                d = a["pooled"]["logp_test"] - b["schemes"][name]["logp_test"]; e[f"pooled PI - segment SPpen [{name}]"] = L.hh_boot(d, a["test_hh"])
        out["pi_minus_sppen"].append(e)
json.dump(out, open(os.path.join(HERE, "res_e8a.json"), "w"), indent=1, default=str)

# ---- figure
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, axs = plt.subplots(1, 2, figsize=(13, 5.6), sharey=False)
lab = {"purpose2": "purpose\n(2 groups)", "time": "time of\nday", "age": "age\n(3 groups)", "purpose3": "purpose\n(3 groups)",
       "gender": "gender", "income": "income\n(3 groups)"}
for ax, city, nm in zip(axs, ("conc", "tc"), ("Gran Concepción (EOD 2015)", "Twin Cities (TBI 2023)")):
    G = [g for g in out["gains"] if g["city"] == city]
    keys = [k for k in ("purpose2", "time", "age", "purpose3", "gender", "income") if any(g["scheme"] == k for g in G)]
    w = 0.19; combos = [("PI", "M1"), ("PI", "M2"), ("SPpen", "M1"), ("SPpen", "M2")]
    cols = {"PI": "#1f6f8b", "SPpen": "#d98e04"}; hat = {"M1": "", "M2": "//"}
    for j, (imp, var) in enumerate(combos):
        for i, k in enumerate(keys):
            g = [x for x in G if x["scheme"] == k and x["imp"] == imp and x["var"] == var]
            if not g: continue
            g = g[0]; x = i + (j - 1.5) * w
            ax.bar(x, g["gain"], w * 0.92, color=cols[imp], hatch=hat[var], edgecolor="white" if var == "M1" else "#fff", alpha=0.95 if var == "M1" else 0.6,
                   label=f"{imp} impedance, {'per-mode A' if var=='M1' else 'common A'}" if i == 0 or not any(kk != k for kk in keys[:i]) and False else None)
            ax.plot([x, x], g["CI95"], color="k", lw=1)
    ax.axhline(0, color="k", lw=0.8); ax.axhline(K1[city], color="crimson", ls="--", lw=1.2)
    ax.text(len(keys) - 0.5, K1[city] + 0.0007, f"PI − SPpen gain K1 = +{K1[city]:.3f}", color="crimson", ha="right", fontsize=9)
    ax.set_xticks(range(len(keys))); ax.set_xticklabels([lab[k] for k in keys], fontsize=9)
    ax.set_title(nm); ax.set_ylabel("held-out log-lik gain per trip\n(segment-specific − pooled)")
    ax.set_ylim(min(-0.012, ax.get_ylim()[0]), max(K1[city] * 1.25, ax.get_ylim()[1]))
from matplotlib.patches import Patch
axs[0].legend(handles=[Patch(color=cols["PI"], label="PI, per-mode A"), Patch(facecolor=cols["PI"], alpha=.6, hatch="//", label="PI, common A"),
                       Patch(color=cols["SPpen"], label="SP-penalised, per-mode A"), Patch(facecolor=cols["SPpen"], alpha=.6, hatch="//", label="SP-penalised, common A")], fontsize=8, loc="upper left")
fig.suptitle("Segment-specific mode betas and constants: held-out gain per trip (95% household bootstrap CI)", fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig_e8_segments.png"), dpi=160)
print("ok", len(out["gains"]), "comparisons;", len(out["flags"]), "flags")
