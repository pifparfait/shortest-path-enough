"""e6a_analyze.py - cross-fitted evaluation, latent classes, nested spatial block bootstrap, controls, placebo. See E6_PROTOCOL.md."""
import json, os, sys, glob
import numpy as np
from multiprocessing import Pool
from scipy.special import logsumexp

HERE = os.path.dirname(os.path.abspath(__file__))
LAMBDAS = (-1.0, -0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
THETAS = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
EPS = np.round(np.geomspace(0.005, 0.9, 34), 4)
SEED, B, NSTART = 2015, 1000, 12
PAR = {"sp": [(l, e) for l in LAMBDAS for e in EPS], "pi": [(l, t) for l in LAMBDAS for t in THETAS]}
ZERO = {f: np.array([p[0] == 0.0 for p in PAR[f]]) for f in PAR}


def load(config):
    d = np.load(os.path.join(HERE, f"data_e6a_{config}.npz"))
    return d


def mats(d, mid):
    s = "_mid" if mid else ""
    X = {"sp": d["LLsp" + s].reshape(-1, d["nR"]), "pi": d["LLpi" + s].reshape(-1, d["nR"])}
    return X, (d["nsteps_mid"] if mid else d["nsteps"]).astype(float)


def blocks_of(d):
    xy = d["start_xy"]; key = np.floor(xy / 2.0).astype(int)
    _, b = np.unique(key, axis=0, return_inverse=True)
    return b.ravel()


def folds_of(blk):
    ub = np.unique(blk); perm = np.random.default_rng(SEED).permutation(len(ub))
    fa = set(ub[perm[: len(ub) // 2]]); return np.array([x in fa for x in blk])


def fit_single(X, idx, allowed):
    s = X[:, idx].sum(1); s = np.where(allowed, s, -np.inf); return int(np.argmax(s))


def fit_mix(X, idx, allowed, K, rng):
    if K == 1:
        c = fit_single(X, idx, allowed); return [c], np.array([1.0]), X[c, idx].sum()
    cand = np.where(allowed)[0]; best = None
    Xi = X[:, idx]
    for _ in range(NSTART):
        cs = list(rng.choice(cand, K, replace=False)); pi = np.full(K, 1 / K); prev = None
        for _ in range(40):
            lg = np.log(pi)[:, None] + Xi[cs]
            ll = logsumexp(lg, 0); r = np.exp(lg - ll)
            pi = np.maximum(r.mean(1), 1e-6); pi /= pi.sum()
            cs = [int(cand[np.argmax(Xi[cand] @ r[k])]) for k in range(K)]
            if prev == cs: break
            prev = cs
        tot = logsumexp(np.log(pi)[:, None] + Xi[cs], 0).sum()
        if best is None or tot > best[2]: best = (cs, pi, tot)
    return best


def fit_best_K(X, idx, allowed, rng, Ks=(1, 2, 3)):
    bic = {}; fits = {}
    for K in Ks:
        cs, pi, ll = fit_mix(X, idx, allowed, K, rng); fits[K] = (cs, pi)
        bic[K] = -2 * ll + (3 * K - 1) * np.log(len(idx))
    K = min(bic, key=bic.get); return K, fits[K]


def mix_ll(X, idx, fit):
    cs, pi = fit; return logsumexp(np.log(pi)[:, None] + X[cs][:, idx], 0)   # per route


def fit_all(Xs, ns, tr, rng, mixtures=True):
    """returns dict model -> fitted spec using training routes tr (indices, with repeats allowed)."""
    out = {}
    for fam in ("sp", "pi"):
        X = Xs[fam]
        out[f"{fam}0"] = ([fit_single(X, tr, ZERO[fam])], np.array([1.0]))
        out[f"{fam}1"] = ([fit_single(X, tr, np.ones(len(ZERO[fam]), bool))], np.array([1.0]))
        if mixtures:
            K, f = fit_best_K(X, tr, np.ones(len(ZERO[fam]), bool), rng); out[f"{fam}mix"] = f; out[f"{fam}K"] = K
    return out


def evaluate(Xs, te, fits):
    res = {}
    for k, f in fits.items():
        if k.endswith("K"): continue
        res[k] = mix_ll(Xs[k[:2] if k[:2] in Xs else k[:2]], te, f).sum() if True else 0
    return res


def run_dir(Xs, ns, tr_idx, te_idx, rng, mixtures=True):
    fits = fit_all(Xs, ns, tr_idx, rng, mixtures)
    ll = {k: mix_ll(Xs[k[:2]], te_idx, f).sum() for k, f in fits.items() if not k.endswith("K")}
    return fits, ll, ns[te_idx].sum()


def crossfit(Xs, ns, fold, subset, rng, mixtures=True):
    A = np.where(fold & subset)[0]; Bi = np.where(~fold & subset)[0]
    tot = {}; steps = 0; fits_all = []
    for tr, te in ((A, Bi), (Bi, A)):
        fits, ll, st = run_dir(Xs, ns, tr, te, rng, mixtures)
        for k, v in ll.items(): tot[k] = tot.get(k, 0) + v
        steps += st; fits_all.append(fits)
    return {k: v / steps for k, v in tot.items()}, fits_all, steps


def boot_one(args):
    seed, Xs, ns, fold, blk, subset, mixtures = args
    rng = np.random.default_rng(seed)
    byb = {}
    for i in np.where(subset)[0]: byb.setdefault(blk[i], []).append(i)
    def draw(mask_fold):
        bl = [b for b in byb if fold[byb[b][0]] == mask_fold]
        pick = rng.choice(len(bl), len(bl)); return np.array([i for p in pick for i in byb[bl[p]]], int)
    tot = {}; steps = 0; lam = {}
    for fa in (True, False):
        tr, te = draw(fa), draw(not fa)
        fits, ll, st = run_dir(Xs, ns, tr, te, rng, mixtures)
        for k, v in ll.items(): tot[k] = tot.get(k, 0) + v
        steps += st
        for fam in ("sp", "pi"):
            lam.setdefault(fam, []).append(PAR[fam][fits[fam + "1"][0][0]][0])
    return {k: v / steps for k, v in tot.items()}, {f: float(np.mean(v)) for f, v in lam.items()}


def summarize(config, mid, subset_name, mixtures, boot=True, pool=None):
    d = load(config); Xs, ns = mats(d, mid); blk = blocks_of(d); fold = folds_of(blk)
    subset = np.ones(d["nR"], bool)
    if subset_name == "no_green_ends": subset = ~d["endgreen"]
    rng = np.random.default_rng(1)
    pt, fits, steps = crossfit(Xs, ns, fold, subset, rng, mixtures)
    out = {"routes": int(subset.sum()), "test_steps": float(steps), "LL_per_step": pt,
           "fits_dirA": {k: (v if k.endswith("K") else {"cells": [PAR[k[:2]][c] for c in v[0]], "pi": [float(x) for x in v[1]]}) for k, v in fits[0].items()}}
    comps = [("sp1", "sp0"), ("pi1", "pi0"), ("pi1", "sp1"), ("pi0", "sp0"), ("pi1", "sp0")] + ([("spmix", "sp1"), ("pimix", "pi1"), ("spmix", "sp0"), ("pimix", "sp0")] if mixtures else [])
    out["gain"] = {f"{a}-{b}": pt[a] - pt[b] for a, b in comps}
    if boot:
        args = [(1000 + s, Xs, ns, fold, blk, subset, mixtures) for s in range(B)]
        res = pool.map(boot_one, args, chunksize=10)
        out["gain_CI95"] = {f"{a}-{b}": [float(x) for x in np.percentile([r[0][a] - r[0][b] for r in res], [2.5, 97.5])] for a, b in comps}
        out["lambda_boot"] = {f: {"mean": float(np.mean([r[1][f] for r in res])), "CI95": [float(x) for x in np.percentile([r[1][f] for r in res], [2.5, 97.5])]} for f in ("sp", "pi")}
    return out


def profile_classes(config="primary"):
    d = load(config); Xs, ns = mats(d, False); out = {}
    rng = np.random.default_rng(3)
    for fam in ("sp", "pi"):
        X = Xs[fam]; idx = np.arange(d["nR"]); K, (cs, pi) = fit_best_K(X, idx, np.ones(len(ZERO[fam]), bool), rng)
        lg = np.log(pi)[:, None] + X[cs]; r = np.exp(lg - logsumexp(lg, 0)); hard = r.argmax(0)
        ratio = d["route_len"] / np.maximum(d["sp_len"], 1e-9)
        out[fam] = {"K": K, "classes": [{"param(lambda,eps|theta)": PAR[fam][c], "weight": float(p), "n_routes": int((hard == k).sum()),
                    "median_circuity_ratio": float(np.median(ratio[hard == k])) if (hard == k).any() else None,
                    "median_length_km": float(np.median(d["route_len"][hard == k])) if (hard == k).any() else None,
                    "mean_green_share": float(d["green_share"][hard == k].mean()) if (hard == k).any() else None} for k, (c, p) in enumerate(zip(cs, pi))]}
    return out


def profile_lambda(config="primary"):
    d = load(config); Xs, ns = mats(d, False); out = {}
    for fam in ("sp", "pi"):
        X = Xs[fam]; P = PAR[fam]; best = {}
        for l in LAMBDAS:
            sel = [i for i, p in enumerate(P) if p[0] == l]; best[l] = float(X[sel].sum(1).max() / ns.sum())
        out[fam] = best
    return out


if __name__ == "__main__":
    with Pool(8) as pool:
        R = {"primary": summarize("primary", False, "all", True, True, pool)}
        R["C1_no_green_endpoints"] = summarize("primary", False, "no_green_ends", False, True, pool)
        R["C2_middle_steps_only"] = summarize("primary", True, "all", False, True, pool)
        R["C3_both"] = summarize("primary", True, "no_green_ends", False, True, pool)
        for cfg in ("untyped", "trees", "polys"):
            if os.path.exists(os.path.join(HERE, f"data_e6a_{cfg}.npz")):
                R["sens_" + cfg] = summarize(cfg, False, "all", False, True, pool)
    json.dump(R, open(os.path.join(HERE, "res_e6a_partial.json"), "w"), indent=1, default=float)
    R["lambda_profile_full_sample"] = profile_lambda()
    R["latent_classes_full_sample"] = profile_classes()
    # placebo (K=1 only)
    real = R["primary"]["gain"]
    plc = {"sp1-sp0": [], "pi1-pi0": []}
    for f in sorted(glob.glob(os.path.join(HERE, "data_e6a_perm*.npz"))):
        d = load(os.path.basename(f)[9:-4]); Xs, ns = mats(d, False); blk = blocks_of(d); fold = folds_of(blk)
        pt, _, _ = crossfit(Xs, ns, fold, np.ones(d["nR"], bool), np.random.default_rng(1), False)
        plc["sp1-sp0"].append(pt["sp1"] - pt["sp0"]); plc["pi1-pi0"].append(pt["pi1"] - pt["pi0"])
    R["placebo"] = {k: {"n": len(v), "p95": float(np.percentile(v, 95)) if v else None, "max": float(max(v)) if v else None,
                        "real": real[k], "real_exceeds_p95": bool(v and real[k] > np.percentile(v, 95))} for k, v in plc.items()}
    json.dump(R, open(os.path.join(HERE, "res_e6a.json"), "w"), indent=1, default=float)
    print(json.dumps({k: (v if k.startswith("lambda") or k in ("placebo",) else {"gain": v.get("gain"), "CI": v.get("gain_CI95"), "lam": v.get("lambda_boot")}) for k, v in R.items() if k != "latent_classes_full_sample"}, indent=1, default=float))
