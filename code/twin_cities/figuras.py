"""Figure for E2B: gains and 95% CIs, Twin Cities vs Gran Concepción.   python figuras.py"""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
T = json.load(open(os.path.join(HERE, "res_e2b.json")))["comparisons"]
AM = json.load(open(os.path.join(HERE, "res_e2b_am1.json")))["comparisons"]   # converged b2 (Amendment 1)
for i in ("PI", "SPpen"):
    T[f"K2'' MNL(common A_d) - b2 [{i}]"] = AM[f"K2'' MNL(common A_d) - b2 [{i}] (converged b2)"]
C0 = json.load(open(os.path.join(HERE, "..", "gran_concepcion", "res_eod_e2.json")))["comparisons"]
C1 = json.load(open(os.path.join(HERE, "..", "gran_concepcion", "res_eod_e2_am1.json")))["comparisons"]
rows = [("K1: PI − SP-pen (nested)", T["K1 nested PI - nested SPpen"], C1["K1 nested PI - nested SPpen (extended grids)"]),
        ("K2: nested − separate (PI)", T["K2 nested - separate [PI]"], C0["K2 nested - separate [PI]"]),
        ("K2′: MNL − b1 (PI)", T["K2' MNL(common A_d) - b1 [PI]"], C1["K2' MNL(common A_d) - b1 [PI]"]),
        ("K2″: MNL − b2 (PI)", T["K2'' MNL(common A_d) - b2 [PI]"], C1["K2'' MNL(common A_d) - b2 [PI]"]),
        ("K2″: MNL − b2 (SP-pen)", T["K2'' MNL(common A_d) - b2 [SPpen]"], C1["K2'' MNL(common A_d) - b2 [SPpen]"]),
        ("K2″: MNL − b2 (SP)", T["K2'' MNL(common A_d) - b2 [SP]"], C1["K2'' MNL(common A_d) - b2 [SP]"]),
        ("K3: nested − MNL (PI)", T["K3 nested - MNL [PI]"], C0["K3 nested - MNL [PI]"])]
fig, ax = plt.subplots(figsize=(8, 4.6))
for k, (lab, a, b) in enumerate(rows):
    for dy, d, col, name in ((0.17, a, "#1b6ca8", "Twin Cities (TBI 2023)"), (-0.17, b, "#c2792b", "Gran Concepción (EOD 2015)")):
        y = len(rows) - 1 - k + dy
        ax.errorbar(d["gain"], y, xerr=[[d["gain"] - d["CI95"][0]], [d["CI95"][1] - d["gain"]]], fmt="o", color=col, capsize=3,
                    label=name if k == 0 else None)
ax.axvline(0, color="k", lw=0.8)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1])
ax.set_xlabel("Gain in test log-likelihood per trip (95% bootstrap CI over origin zones)")
ax.set_title("E2 replication: free energy as common currency"); ax.legend(loc="lower right", frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "figuras", "e2b_comparisons.png"), dpi=200)
