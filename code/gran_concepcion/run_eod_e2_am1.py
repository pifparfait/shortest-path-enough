"""
run_eod_e2_am1.py — Amendment 1 to E2_PROTOCOLO.md (10 Nov 2026, after seeing results).
 (a) extend the penalised-SP grids that landed on their edge (step cost up to 10.24 km, log-degree λ up to 8),
     re-select SPpen per mode, rerun K1;
 (b) fairer K2: b1 = separate models with a global mode split; b2 = joint MNL with its own A_d per mode.
Same partition, seeds and bootstrap as E2.  Original E2 files are untouched; output res_eod_e2_am1.json.
"""
import json
import multiprocessing as mp
import os
import pickle
import shutil
import sys
import tempfile
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

import run_eod as E
import run_eod_e2 as M

EXTRA_STEP = (2.56, 5.12, 10.24)
EXTRA_LAM = (2.0, 4.0, 8.0)


def fp_b2(Cs, beta, Tk, A0=None, iters=300):
    Oi = sum(T.sum(1) for T in Tk)
    Dj = []
    for T in Tk:
        d = T.sum(0) + E.ALPHA; Dj.append(d * T.sum() / d.sum())
    sh = np.min([b * C for b, C in zip(beta, Cs)], axis=0).min(1, keepdims=True)
    K = [np.exp(-(b * C - sh)) for b, C in zip(beta, Cs)]
    for k in range(3): np.fill_diagonal(K[k], 0)
    A = [d.copy() for d in Dj] if A0 is None else [a.copy() for a in A0]
    for _ in range(iters):
        den = sum(K[k] @ A[k] for k in range(3))
        r = Oi / np.maximum(den, 1e-300)
        A = [A[k] * Dj[k] / np.maximum(A[k] * (K[k].T @ r), 1e-300) for k in range(3)]
        s = np.mean(np.concatenate(A)); A = [a / s for a in A]
    return A


def b2_logp(Cs, beta, A):
    L = [np.log(A[k])[None, :] - beta[k] * Cs[k] for k in range(3)]
    for l in L: np.fill_diagonal(l, -np.inf)
    lse = logsumexp(np.stack(L), axis=0)
    lse = logsumexp(lse, axis=1)[:, None]
    return [l - lse for l in L]


def fit_b2(Cs, Ttr, label):
    ntr = sum(T.sum() for T in Ttr)
    beta = np.array([1.0, 0.5, 0.1]); A = None; prev = -np.inf
    def ll(b, A):
        lj = b2_logp(Cs, b, A)
        return sum((Ttr[k] * np.where(Ttr[k] > 0, lj[k], 0)).sum() for k in range(3))
    for it in range(40):
        A = fp_b2(Cs, beta, Ttr, A)
        beta = minimize(lambda b: -ll(b, A) / ntr, beta, method="L-BFGS-B", bounds=[(1e-4, 10)] * 3).x
        A = fp_b2(Cs, beta, Ttr, A)
        cur = ll(beta, A)
        print(f"  [{label}] outer {it} ll/trip={cur/ntr:.6f}", flush=True)
        if abs(cur - prev) / ntr < 1e-7: break
        prev = cur
    return beta, A


def job(args):
    imp, struct = args
    D = M.CTX["data"]
    if struct not in ("b1", "b2"):
        return M.stage2_one(args)
    Cs = M.load(D["chosen"], imp); Ttr, Tte = D["Ttr"], D["Tte"]; t0 = time.time(); lab = f"{imp}/{struct}"
    if struct == "b1":
        Ls, share, bs = M.fit_separate(Cs, Ttr, lab)
        n = np.array([Ttr[k].sum() for k in range(3)]); share = np.tile(n / n.sum(), (share.shape[0], 1))
        lPd, lPm = M.sep_pred(Ls, share); info = {"betas": dict(zip(map(M.EN.get, M.MODES), bs))}
    else:
        beta, A = fit_b2(Cs, Ttr, lab)
        lj = b2_logp(Cs, beta, A); lPd = logsumexp(np.stack(lj), axis=0)
        lPm = [lj[k] - lPd for k in range(3)]; info = {"betas": dict(zip(map(M.EN.get, M.MODES), beta.tolist()))}
    po = M.per_origin(lPd, lPm, Tte); nt = sum(T.sum() for T in Tte)
    info.update({"imp": imp, "struct": struct, "ll_test": float(po["joint"].sum() / nt),
                 "ll_test_dest": float(po["dest"].sum() / nt), "ll_test_mode": float(po["mode"].sum() / nt),
                 "seconds": round(time.time() - t0)})
    print(f"[{lab}] test ll/trip={info['ll_test']:.4f} {info['seconds']} s", flush=True)
    return (imp, struct), info, po


def stage1_extra(chosen, prof, cells, shp, tr, t0):
    changed = {}
    for m in M.MODES:
        G, nodes = M.build_graph(m, cells, shp)
        ctx = os.path.join(M.TMP_DIR, "ctx.pkl")
        pickle.dump(dict(G=G, nodes=nodes, Ttr=tr[m], modo=m), open(ctx, "wb"))
        specs = [("sp_step", x) for x in EXTRA_STEP] + [("sp_logdeg", x) for x in EXTRA_LAM]
        res = {}
        with mp.get_context("spawn").Pool(6, initializer=M._init, initargs=(ctx,)) as pool:
            for s, r in pool.imap_unordered(M.task1, specs):
                res[s] = r; prof[m][f"{s[0]}_{s[1]}"] = r["ll_fit"]
                print(f"[{m}] extra {s} fit={r['ll_fit']:.4f} ({time.time()-t0:.0f} s)", flush=True)
        s, r = max(res.items(), key=lambda t: t[1]["ll_fit"])
        old = chosen[m]["SPpen"]
        if r["ll_fit"] > old["ll_fit"]:
            dst = os.path.join(E.HERE, "data", "e2am1_" + os.path.basename(r["path"])); shutil.copy(r["path"], dst)
            changed[m] = {"old": (old["kind"], old["param"], old["ll_fit"]), "new": (s[0], s[1], r["ll_fit"])}
            chosen[m]["SPpen"] = {"kind": s[0], "param": s[1], "ll_fit": r["ll_fit"], "beta_single": r["beta"], "path": dst}
        print(f"[{m}] SPpen now {chosen[m]['SPpen']['kind']}({chosen[m]['SPpen']['param']}) {chosen[m]['SPpen']['ll_fit']:.4f}", flush=True)
    return changed


def main(shp, procs=11):
    t0 = time.time()
    v, cells, n_all = M.prep(); nc = len(cells)
    tr, te, chosen, prof = pickle.load(open(os.path.join(E.HERE, "e2_stage1.pkl"), "rb"))
    changed = stage1_extra(chosen, prof, cells, shp, tr, t0)
    shutil.rmtree(M.TMP_DIR, ignore_errors=True)
    Ttr = [tr[m] for m in M.MODES]; Tte = [te[m] for m in M.MODES]
    dpath = os.path.join(tempfile.gettempdir(), "e2_am1_stage2.pkl")
    pickle.dump(dict(chosen=chosen, Ttr=Ttr, Tte=Tte), open(dpath, "wb"))
    jobs = [("PI", "nested"), ("SPpen", "nested")] + [(i, s) for i in M.IMPS for s in ("mnl", "b1", "b2")]
    res, PO = {}, {}
    with mp.get_context("spawn").Pool(min(procs, len(jobs)), initializer=M._init2, initargs=(dpath,)) as pool:
        for key, info, po in pool.imap_unordered(job, jobs):
            res[key] = info; PO[key] = po
    rng = np.random.default_rng(0); idx = [rng.integers(0, nc, nc) for _ in range(1000)]
    wall = sum(T.sum(1) for T in Tte)

    def boot(a, b, mode=None):
        if mode is None: dd = PO[a]["joint"] - PO[b]["joint"]; w = wall
        else: dd = PO[a]["joint_m"][mode] - PO[b]["joint_m"][mode]; w = Tte[mode].sum(1)
        bs = [dd[i].sum() / max(w[i].sum(), 1) for i in idx]
        return {"gain": float(dd.sum() / w.sum()), "CI95": [float(x) for x in np.percentile(bs, [2.5, 97.5])]}
    comps = {"K1 nested PI - nested SPpen (extended grids)": boot(("PI", "nested"), ("SPpen", "nested"))}
    for m in range(3):
        comps[f"K1 ... [{M.EN[M.MODES[m]]} test trips only]"] = boot(("PI", "nested"), ("SPpen", "nested"), m)
    for i in M.IMPS:
        comps[f"K2' MNL(common A_d) - b1 [{i}]"] = boot((i, "mnl"), (i, "b1"))
        comps[f"K2'' MNL(common A_d) - b2 [{i}]"] = boot((i, "mnl"), (i, "b2"))
    out = {"grid_changes": changed,
           "chosen_SPpen": {M.EN[m]: {k: vv for k, vv in chosen[m]["SPpen"].items() if k != "path"} for m in M.MODES},
           "car_PI_theta_profile_r9": {k: v for k, v in prof["auto"].items() if k.startswith("pi_")},
           "SPpen_profiles": {M.EN[m]: {k: v for k, v in prof[m].items() if k.startswith("sp_")} for m in M.MODES},
           "models": {f"{i}/{s}": res[(i, s)] for (i, s) in res}, "comparisons": comps, "seconds": round(time.time() - t0)}
    json.dump(out, open(os.path.join(E.HERE, "res_eod_e2_am1.json"), "w"), ensure_ascii=False, indent=2)
    print(json.dumps(comps, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
