"""audit_gt5km.py - Concepcion walking K1 audit (long trips). Fits nested PI and SPpen (stored stage-1 choices, as in res_eod_e2.json),
saves per-pair log-probs, then audits the walking test trips by distance. Output: audit_gt5km_raw.json + audit_cache.npz"""
import json, multiprocessing as mp, os, pickle, sys, tempfile, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); F = os.path.join(HERE, "..")
gc = os.path.join(F, "gran_concepcion"); bb = os.path.join(F, "codigo", "bluebikes")
os.environ["E2_TMP"] = tempfile.mkdtemp(prefix="audit_"); sys.path[:0] = [gc, bb]
CACHE = os.path.join(HERE, "audit_cache.npz")

def work(key):
    import run_eod_e2 as M
    C = M.CTX["data"]; Cs = M.load(C["chosen"], key); th_, th, A = None, None, None
    info, th, A = M.fit_nested(Cs, C["Ttr"], None, key, hess=False)
    lPd, lPm = M.nested_pred(th, A, Cs, None)
    return key, info, lPd.astype(np.float32), [x.astype(np.float32) for x in lPm]

def main():
    import run_eod_e2 as M
    v, cells, _ = M.prep(); nc = len(cells); cid = {c: k for k, c in enumerate(cells)}
    tr, te, chosen, prof = pickle.load(open(os.path.join(gc, "e2_stage1.pkl"), "rb"))
    v["o"] = v.oc.map(cid); v["d"] = v.dc.map(cid); v.to_pickle(os.path.join(HERE, "audit_v.pkl"))
    if not os.path.exists(CACHE):
        Ttr = [tr[m] for m in M.MODES]; Tte = [te[m] for m in M.MODES]
        dp = os.path.join(tempfile.gettempdir(), "audit_stage2.pkl"); pickle.dump(dict(chosen=chosen, Ttr=Ttr, Tte=Tte), open(dp, "wb"))
        arr = {}; infos = {}
        with mp.get_context("spawn").Pool(2, initializer=M._init2, initargs=(dp,)) as pool:
            for key, info, lPd, lPm in pool.imap_unordered(work, ["PI", "SPpen"]):
                arr[key + "_d"] = lPd; infos[key] = info
                for k in range(3): arr[f"{key}_m{k}"] = lPm[k]
                print(key, info["ll_fit"], flush=True)
        np.savez(CACHE, **arr); json.dump(infos, open(os.path.join(HERE, "audit_fits.json"), "w"), default=float)
    # walking-graph shortest path distance (km): stored plain-SP cost matrix of walking
    Csp = np.load(chosen["a pie"]["SP"]["path"]).astype(np.float32); np.save(os.path.join(HERE, "audit_Csp_shape.npy"), np.array(Csp.shape))
    print("done fits; Csp", Csp.shape, flush=True)

if __name__ == "__main__":
    main()
