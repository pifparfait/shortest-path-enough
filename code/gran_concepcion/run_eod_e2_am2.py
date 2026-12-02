"""
run_eod_e2_am2.py — Amendment 2 to E2_PROTOCOLO.md (11 Nov 2026): refit b2 (joint MNL with own A_d per mode) to convergence.
In run_eod_e2_am1.py fit_b2 stopped at the 40-iteration cap (all three impedances) from the arbitrary start beta=(1,.5,.1).
Here: start from the MNL betas of the same impedance, up to 400 outer iterations, tolerance 1e-9 per trip.
Rivals, SPpen selection (Am. 1), partition, bootstrap (1000, seed 0) unchanged.  Output: res_eod_e2_am2.json.
"""
import json, multiprocessing as mp, os, pickle, sys, tempfile, time
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
import run_eod as E
import run_eod_e2 as M
import run_eod_e2_am1 as A

B0 = {}


def fit_b2w(Cs, Ttr, label, beta0, iters=400, tol=1e-9):
    ntr = sum(T.sum() for T in Ttr); beta = np.array(beta0, float); Ad = None; prev = -np.inf
    def ll(b, a):
        lj = A.b2_logp(Cs, b, a)
        return sum((Ttr[k] * np.where(Ttr[k] > 0, lj[k], 0)).sum() for k in range(3))
    for it in range(iters):
        Ad = A.fp_b2(Cs, beta, Ttr, Ad)
        beta = minimize(lambda b: -ll(b, Ad) / ntr, beta, method="L-BFGS-B", bounds=[(1e-4, 10)] * 3).x
        Ad = A.fp_b2(Cs, beta, Ttr, Ad); cur = ll(beta, Ad)
        if it % 10 == 0: print(f"  [{label}] outer {it} ll/trip={cur/ntr:.7f}", flush=True)
        if abs(cur - prev) / ntr < tol: break
        prev = cur
    print(f"  [{label}] stopped at outer {it} ll/trip={cur/ntr:.7f}", flush=True)
    return beta, Ad, it + 1, cur / ntr


def job(args):
    imp, struct = args
    if struct == "mnl": return M.stage2_one(args)
    D = M.CTX["data"]; Cs = M.load(D["chosen"], imp); Ttr, Tte = D["Ttr"], D["Tte"]; t0 = time.time()
    beta, Ad, n, llfit = fit_b2w(Cs, Ttr, f"{imp}/b2", B0[imp])
    lj = A.b2_logp(Cs, beta, Ad); lPd = logsumexp(np.stack(lj), axis=0); lPm = [lj[k] - lPd for k in range(3)]
    po = M.per_origin(lPd, lPm, Tte); nt = sum(T.sum() for T in Tte)
    info = {"imp": imp, "struct": struct, "betas": dict(zip(map(M.EN.get, M.MODES), beta.tolist())), "outer_iterations": n, "ll_fit": float(llfit),
            "ll_test": float(po["joint"].sum() / nt), "ll_test_dest": float(po["dest"].sum() / nt), "ll_test_mode": float(po["mode"].sum() / nt)}
    print(f"[{imp}/b2] test ll/trip={info['ll_test']:.4f}", flush=True)
    return (imp, struct), info, po


def _init(path, b0):
    M._init2(path); B0.update(b0)


def main():
    HERE = E.HERE
    am1 = json.load(open(os.path.join(HERE, "res_eod_e2_am1.json")))
    b0 = {i: am1["models"][f"{i}/mnl"]["theta"][2:5] for i in M.IMPS}
    tr, te, chosen, prof = pickle.load(open(os.path.join(HERE, "e2_stage1.pkl"), "rb"))
    for m, ch in am1["grid_changes"].items():   # Am. 1 re-selected SPpen for walk
        old = chosen[m]["SPpen"]; new = ch["new"]
        chosen[m]["SPpen"] = {**old, "kind": new[0], "param": new[1], "ll_fit": new[2],
                              "path": os.path.join(HERE, "data", f"e2am1_{M.EN[m]}_{new[0]}_{new[1]}.npy".replace("walk", "a_pie"))}
        assert os.path.exists(chosen[m]["SPpen"]["path"]), chosen[m]["SPpen"]["path"]
    Ttr = [tr[m] for m in M.MODES]; Tte = [te[m] for m in M.MODES]; nc = Ttr[0].shape[0]
    dpath = os.path.join(tempfile.gettempdir(), "e2_am2_stage2.pkl")
    pickle.dump(dict(chosen=chosen, Ttr=Ttr, Tte=Tte), open(dpath, "wb"))
    jobs = [(i, s) for i in M.IMPS for s in ("mnl", "b2")]
    res, PO = {}, {}
    with mp.get_context("spawn").Pool(6, initializer=_init, initargs=(dpath, b0)) as pool:
        for key, info, po in pool.imap_unordered(job, jobs):
            res[key] = info; PO[key] = po
    rng = np.random.default_rng(0); idx = [rng.integers(0, nc, nc) for _ in range(1000)]
    wall = sum(T.sum(1) for T in Tte)
    def boot(a, b):
        dd = PO[a]["joint"] - PO[b]["joint"]; bs = [dd[i].sum() / max(wall[i].sum(), 1) for i in idx]
        return {"gain": float(dd.sum() / wall.sum()), "CI95": [float(x) for x in np.percentile(bs, [2.5, 97.5])]}
    comps = {f"K2'' MNL(common A_d) - b2 [{i}] (converged b2)": boot((i, "mnl"), (i, "b2")) for i in M.IMPS}
    json.dump({"models": {f"{i}/{s}": res[(i, s)] for (i, s) in res}, "comparisons": comps}, open(os.path.join(HERE, "res_eod_e2_am2.json"), "w"), indent=2, default=str)
    print(json.dumps(comps, indent=1))


if __name__ == "__main__":
    main()
