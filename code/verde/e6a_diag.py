"""e6a_diag.py - EXPLORATORY diagnostic (not in the frozen protocol): are the latent-class gains due to green or to heterogeneity in eps/theta?
Mixtures restricted to lambda = 0 cells, same cross-fit and nested spatial block bootstrap."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
import numpy as np
import e6a_analyze as A

def fit_all0(Xs, ns, tr, rng, mixtures=True):
    out = {}
    for fam in ("sp", "pi"):
        X = Xs[fam]; Z = A.ZERO[fam]; allc = np.ones(len(Z), bool)
        out[f"{fam}0"] = ([A.fit_single(X, tr, Z)], np.array([1.0]))
        out[f"{fam}1"] = ([A.fit_single(X, tr, allc)], np.array([1.0]))
        out[f"{fam}mix"] = A.fit_best_K(X, tr, Z, rng)[1]          # mixture over (eps|theta) only, lambda = 0
        out[f"{fam}mixG"] = A.fit_best_K(X, tr, allc, rng)[1]      # mixture with free lambda (as in the protocol)
    return out
A.fit_all = fit_all0

if __name__ == "__main__":
    d = A.load("primary"); Xs, ns = A.mats(d, False); blk = A.blocks_of(d); fold = A.folds_of(blk); sub = np.ones(d["nR"], bool)
    pt, _, _ = A.crossfit(Xs, ns, fold, sub, np.random.default_rng(1), True)
    with Pool(8) as pool:
        res = pool.map(A.boot_one, [(1000 + s, Xs, ns, fold, blk, sub, True) for s in range(300)], chunksize=10)
    comps = [("spmix", "sp0"), ("spmixG", "spmix"), ("pimix", "pi0"), ("pimixG", "pimix")]
    out = {"LL": pt, "gain": {f"{a}-{b}": pt[a] - pt[b] for a, b in comps},
           "CI95": {f"{a}-{b}": [float(x) for x in np.percentile([r[0][a] - r[0][b] for r in res], [2.5, 97.5])] for a, b in comps}}
    json.dump(out, open(os.path.join(A.HERE, "res_e6a_diag.json"), "w"), indent=1, default=float); print(json.dumps(out, indent=1, default=float))
