import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
o = json.load(open("res_e9.json")); Ns = [int(k) for k in o["N"]]; z = np.load("res/e9_flows_Nmax.npz")
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
dec = [o["N"][str(n)]["decisions"]["seconds"] for n in Ns]; rt = [sum(r["seconds"] for r in o["N"][str(n)]["routes"].values()) for n in Ns]
pre = sum(s["precompute_impedance_policy_and_exact_flows_s"] for s in o["stages"].values())
ax[0].loglog(Ns, dec, "o-", label="destination + mode decisions"); ax[0].loglog(Ns, rt, "s-", label="route sampling (all N routes)")
ax[0].axhline(pre, color="gray", ls="--", label=f"impedance + policy precompute, one-off ({pre:.0f} s)")
ax[0].set_xlabel("number of agents N"); ax[0].set_ylabel("wall time (s)"); ax[0].set_title("Wall time vs N (1 CPU core)"); ax[0].legend(fontsize=8)
col = {"walk": "#1f6f8b", "bike": "#2a9d55", "car": "#d98e04"}
for m in ("walk", "bike", "car"):
    ax[1].loglog(Ns, [o["N"][str(n)]["routes"][m]["link_flows"]["nrmse"] for n in Ns], "o-", color=col[m], label=f"{m}: link flows")
    ax[1].loglog(Ns, [o["N"][str(n)]["routes"][m]["cell_visits"]["nrmse"] for n in Ns], "s--", color=col[m], label=f"{m}: cell visits")
ax[1].loglog(Ns, [o["N"][str(n)]["decisions"]["destination_share"]["nrmse"] for n in Ns], "k^-", label="destination shares")
r = np.array(Ns, float); ax[1].loglog(r, 0.5 * (r / r[0]) ** -0.5, "k:", label="1/√N")
ax[1].set_xlabel("number of agents N"); ax[1].set_ylabel("relative RMSE vs exact expectation"); ax[1].set_title("Error shrinks as 1/√N"); ax[1].legend(fontsize=7, ncol=2)
for m in ("walk", "car"):
    s, e = z[f"{m}_sim_link"], z[f"{m}_exp_link"]; k = np.random.default_rng(0).choice(len(s), min(20000, len(s)), replace=False)
    ax[2].scatter(e[k] + 0.5, s[k] + 0.5, s=3, alpha=0.3, color=col[m], label=f"{m} (r={o['N'][str(Ns[-1])]['routes'][m]['link_flows']['corr']:.4f})")
mx = 1e4; ax[2].plot([0.5, mx], [0.5, mx], "k-", lw=0.8); ax[2].set_xscale("log"); ax[2].set_yscale("log")
ax[2].set_xlabel("exact expected link traversals"); ax[2].set_ylabel(f"simulated link traversals (N = {Ns[-1]:,})"); ax[2].set_title("Simulated vs exact link flows"); ax[2].legend(fontsize=8)
fig.tight_layout(); fig.savefig("fig_e9_scale.png", dpi=160)
