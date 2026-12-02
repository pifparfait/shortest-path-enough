import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(H, "res_e6b.json"))); P = json.load(open(os.path.join(H, "res_e6b_placebo.json")))
LAM = [-1.0, -0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4)); col = {"leisure": "#2a9d8f", "work": "#6a4c93"}
for g in ("leisure", "work"):
    d = R[g + "|all"]["profile_test_LL"]; y = [(d["A"]["pi2.0"][str(l)][1] + d["B"]["pi2.0"][str(l)][1]) / 2 for l in LAM]
    ax[0].plot(LAM, [v - y[2] for v in y], "o-", color=col[g], label={"leisure": "Leisure (641 trips)", "work": "Work and errands (1,078)"}[g])
ax[0].axhline(0, color="grey", lw=.8); ax[0].set_xlabel("green weight λ"); ax[0].set_ylabel("test log-lik. per trip vs λ = 0"); ax[0].legend(frameon=False)
ax[0].set_title("a) Fit improves with λ for every purpose (edge of grid)")
real = {"leisure": 0.0198, "work": 0.0575}
for i, g in enumerate(("leisure", "work")):
    ax[1].boxplot([p[g]["gain"] for p in P], positions=[i], widths=.5, showfliers=False)
    ax[1].plot([i], [real[g]], "D", color=col[g], ms=9, label=f"real green ({g})")
ax[1].set_xticks([0, 1]); ax[1].set_xticklabels(["Leisure", "Work and errands"]); ax[1].set_ylabel("gain at selected λ (PI θ = 2)")
ax[1].set_title("b) Real green (diamond) vs 50 placebo layers"); ax[1].legend(frameon=False, loc="upper left")
b = R["bootstrap_PI2"]; rows = [("λ leisure", b["lambda_leisure"]["mean"], b["lambda_leisure"]["CI95"]), ("λ work and errands", b["lambda_work"]["mean"], b["lambda_work"]["CI95"]),
                               ("λ leisure − λ work", b["lambda_leisure_minus_work"]["mean"], b["lambda_leisure_minus_work"]["CI95"])]
for i, (n, m, ci) in enumerate(rows): ax[2].errorbar(m, i, xerr=[[m - ci[0]], [ci[1] - m]], fmt="o", color="#333", capsize=3)
ax[2].set_yticks(range(3)); ax[2].set_yticklabels([r[0] for r in rows]); ax[2].invert_yaxis(); ax[2].axvline(0, color="grey", lw=.8)
ax[2].set_title(f"c) Nested block bootstrap (B = {b['B']}); grid max is 2"); ax[2].set_xlabel("green weight")
plt.tight_layout(); plt.savefig(os.path.join(H, "e6b_green_destinations.png"), dpi=160)
