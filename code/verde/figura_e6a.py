import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(H, "res_e6a.json"))); D = json.load(open(os.path.join(H, "res_e6a_diag.json")))
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
pr = R["lambda_profile_full_sample"]
for fam, lab, c in (("sp", "Shortest path + detour", "#1b6ca8"), ("pi", "Path integral", "#d1495b")):
    l = sorted(map(float, pr[fam])); ax[0].plot(l, [pr[fam][str(x)] for x in l], "o-", color=c, label=lab)
ax[0].axvline(0, color="grey", lw=.8, ls=":"); ax[0].set_xlabel("green weight λ (cost × exp(−λ·green))"); ax[0].set_ylabel("log-likelihood per step (full sample)")
ax[0].set_title("a) Likelihood is flat or falls with λ"); ax[0].legend(frameon=False)
names = [("sp1-sp0", "SP: green − no green"), ("pi1-pi0", "PI: green − no green"), ("pi1-sp1", "PI − SP (both green)"), ("spmix-sp1", "SP: 3 classes − 1 class"), ("pimix-pi1", "PI: 3 classes − 1 class")]
p = R["primary"]
for i, (k, lab) in enumerate(names):
    g, ci = p["gain"][k], p["gain_CI95"][k]; ax[1].errorbar(g, i, xerr=[[g - ci[0]], [ci[1] - g]], fmt="o", color="#333", capsize=3)
ax[1].set_yticks(range(len(names))); ax[1].set_yticklabels([n[1] for n in names]); ax[1].axvline(0, color="grey", lw=.8); ax[1].invert_yaxis()
ax[1].set_xlabel("out-of-sample gain in log-lik. per step (95% nested block bootstrap)"); ax[1].set_title("b) Cross-fitted gains, Boston–Cambridge bike routes")
dn = [("spmix-sp0", "SP: classes in ε only (λ=0)"), ("spmixG-spmix", "SP: adding free λ per class"), ("pimix-pi0", "PI: classes in θ only (λ=0)"), ("pimixG-pimix", "PI: adding free λ per class")]
for i, (k, lab) in enumerate(dn):
    g, ci = D["gain"][k], D["CI95"][k]; ax[2].errorbar(g, i, xerr=[[g - ci[0]], [ci[1] - g]], fmt="o", color="#333", capsize=3)
ax[2].set_yticks(range(len(dn))); ax[2].set_yticklabels([n[1] for n in dn]); ax[2].axvline(0, color="grey", lw=.8); ax[2].invert_yaxis()
ax[2].set_xlabel("gain in log-lik. per step"); ax[2].set_title("c) Latent classes: detour, not green (exploratory)")
plt.tight_layout(); plt.savefig(os.path.join(H, "e6a_green_routes.png"), dpi=160)
