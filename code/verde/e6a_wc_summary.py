"""e6a_wc_summary.py - Amendment 4, Boston-Cambridge routes with ESA WorldCover canopy: K=1 models, cross-fit, block bootstrap, shifted-layer placebo."""
import glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
import numpy as np
import e6a_analyze as A
if __name__ == "__main__":
    d = A.load("wc"); Xs, ns = A.mats(d, False); blk = A.blocks_of(d); fold = A.folds_of(blk); sub = np.ones(d["nR"], bool)
    pt, fits, steps = A.crossfit(Xs, ns, fold, sub, np.random.default_rng(1), False)
    comps = [("sp1", "sp0"), ("pi1", "pi0"), ("pi1", "sp1")]
    with Pool(6) as pool: res = pool.map(A.boot_one, [(1000 + s, Xs, ns, fold, blk, sub, False) for s in range(300)], chunksize=10)
    out = {"LL": pt, "gain": {f"{a}-{b}": pt[a] - pt[b] for a, b in comps},
           "CI95": {f"{a}-{b}": [float(x) for x in np.percentile([r[0][a] - r[0][b] for r in res], [2.5, 97.5])] for a, b in comps},
           "lambda_boot": {f: {"mean": float(np.mean([r[1][f] for r in res])), "CI95": [float(x) for x in np.percentile([r[1][f] for r in res], [2.5, 97.5])]} for f in ("sp", "pi")},
           "fit_dirA": {k: [A.PAR[k[:2]][c] for c in v[0]] for k, v in fits[0].items() if not k.endswith("K")}}
    pl = {"sp1-sp0": [], "pi1-pi0": []}
    for f in sorted(glob.glob(os.path.join(A.HERE, "data_e6a_wcshift*.npz"))):
        dd = A.load(os.path.basename(f)[9:-4]); X2, n2 = A.mats(dd, False)
        p2, _, _ = A.crossfit(X2, n2, fold, sub, np.random.default_rng(1), False); pl["sp1-sp0"].append(p2["sp1"] - p2["sp0"]); pl["pi1-pi0"].append(p2["pi1"] - p2["pi0"])
    out["placebo"] = {k: {"n": len(v), "mean": float(np.mean(v)), "p95": float(np.percentile(v, 95)), "max": float(max(v)), "share_ge_real": float(np.mean(np.array(v) >= out["gain"][k]))} for k, v in pl.items() if v}
    json.dump(out, open(os.path.join(A.HERE, "res_e6a_wc.json"), "w"), indent=1, default=float); print(json.dumps(out, indent=1, default=float))
