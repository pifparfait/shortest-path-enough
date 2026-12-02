"""
run_eod_e2b_am1.py — Amendment 1 of E2B_PROTOCOLO.md (convergence of the b2 benchmark).

In the main run the b2 fit (joint MNL with its own A_d per mode) stopped at the 40-outer-iteration cap of run_eod_e2_am1.fit_b2
for SPpen (fit nowhere near converged: ll/trip -14.8 -> -8.95, still moving; start beta = (1, .5, .1) is far from the scale of the
penalised costs, which reach hundreds of km) and, marginally, for PI (-5.603103, change 4e-6 per iteration).
Fix: restart b2 from the MNL betas of the same impedance and allow 400 outer iterations; same tolerance (1e-7 per trip).
Rivals, grids, partition, bootstrap (1000, seed 0) unchanged.  Reruns SPpen and PI (b2) plus their MNL (for the paired bootstrap).
"""
import json
import multiprocessing as mp
import os
import pickle
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "gran_concepcion"), os.path.join(HERE, "..", "codigo", "bluebikes")]
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

import run_eod_e2 as M
import run_eod_e2_am1 as A

BETA0 = {}


def fit_b2w(Cs, Ttr, label, beta0, iters=400):
    ntr = sum(T.sum() for T in Ttr)
    beta = np.array(beta0, float); A_ = None; prev = -np.inf
    def ll(b, Ad):
        lj = A.b2_logp(Cs, b, Ad)
        return sum((Ttr[k] * np.where(Ttr[k] > 0, lj[k], 0)).sum() for k in range(3))
    for it in range(iters):
        A_ = A.fp_b2(Cs, beta, Ttr, A_)
        beta = minimize(lambda b: -ll(b, A_) / ntr, beta, method="L-BFGS-B", bounds=[(1e-6, 10)] * 3).x
        A_ = A.fp_b2(Cs, beta, Ttr, A_)
        cur = ll(beta, A_)
        if it % 10 == 0: print(f"  [{label}] outer {it} ll/trip={cur/ntr:.6f}", flush=True)
        if abs(cur - prev) / ntr < 1e-7: break
        prev = cur
    print(f"  [{label}] stopped at outer {it} ll/trip={cur/ntr:.6f}", flush=True)
    return beta, A_, it, cur / ntr


def job(args):
    imp, struct = args
    if struct == "mnl":
        return M.stage2_one(args)
    D = M.CTX["data"]; Cs = M.load(D["chosen"], imp); Ttr, Tte = D["Ttr"], D["Tte"]; t0 = time.time(); lab = f"{imp}/{struct}"
    beta, Ad, it, llfit = fit_b2w(Cs, Ttr, lab, BETA0_FILE[imp])
    lj = A.b2_logp(Cs, beta, Ad); lPd = logsumexp(np.stack(lj), axis=0); lPm = [lj[k] - lPd for k in range(3)]
    po = M.per_origin(lPd, lPm, Tte); nt = sum(T.sum() for T in Tte)
    info = {"imp": imp, "struct": struct, "betas": dict(zip(map(M.EN.get, M.MODES), beta.tolist())), "outer_iterations": it + 1, "ll_fit": float(llfit),
            "ll_test": float(po["joint"].sum() / nt), "ll_test_dest": float(po["dest"].sum() / nt), "ll_test_mode": float(po["mode"].sum() / nt)}
    print(f"[{lab}] test ll/trip={info['ll_test']:.4f}", flush=True)
    return (imp, struct), info, po


BETA0_FILE = {}


def _init(path, b0):
    M._init2(path); BETA0_FILE.update(b0)


def main():
    import run_eod_e2b as X
    res0 = json.load(open(os.path.join(HERE, "res_e2b.json")))
    b0 = {i: res0["models"][f"{i}/mnl"]["theta"][2:5] for i in ("PI", "SPpen")}
    v, cells, zones = X.prep(); nc = len(cells); cid = {c: k for k, c in enumerate(cells)}
    tr = {m: M.counts(v[(v.modo == m) & v.ajuste], cid, nc) for m in M.MODES}
    te = {m: M.counts(v[(v.modo == m) & ~v.ajuste], cid, nc) for m in M.MODES}
    chosen = {m: pickle.load(open(os.path.join(HERE, "data", f"e2b_stage1_{M.EN[m]}.pkl"), "rb"))[0] for m in M.MODES}
    Ttr = [tr[m] for m in M.MODES]; Tte = [te[m] for m in M.MODES]
    dpath = os.path.join(tempfile.gettempdir(), "e2b_am1_stage2.pkl")
    pickle.dump(dict(chosen=chosen, Ttr=Ttr, Tte=Tte), open(dpath, "wb"))
    jobs = [("PI", "mnl"), ("SPpen", "mnl"), ("PI", "b2"), ("SPpen", "b2")]
    res, PO = {}, {}
    with mp.get_context("spawn").Pool(4, initializer=_init, initargs=(dpath, b0)) as pool:
        for key, info, po in pool.imap_unordered(job, jobs):
            res[key] = info; PO[key] = po
    rng = np.random.default_rng(0); idx = [rng.integers(0, nc, nc) for _ in range(1000)]
    wall = sum(T.sum(1) for T in Tte)

    def boot(a, b):
        dd = PO[a]["joint"] - PO[b]["joint"]
        bs = [dd[i].sum() / max(wall[i].sum(), 1) for i in idx]
        return {"gain": float(dd.sum() / wall.sum()), "CI95": [float(x) for x in np.percentile(bs, [2.5, 97.5])]}
    comps = {f"K2'' MNL(common A_d) - b2 [{i}] (converged b2)": boot((i, "mnl"), (i, "b2")) for i in ("PI", "SPpen")}
    out = {"models": {f"{i}/{s}": res[(i, s)] for (i, s) in res}, "comparisons": comps}
    json.dump(out, open(os.path.join(HERE, "res_e2b_am1.json"), "w"), indent=2, default=str)
    print(json.dumps(comps, indent=1))


if __name__ == "__main__":
    main()
