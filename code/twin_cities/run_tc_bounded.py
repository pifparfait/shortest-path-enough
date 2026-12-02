"""Twin Cities walking SPpen with a bounded per-crossing step grid (<=1 km), fixed a priori: {0, .04, .08, .16, .32, .64, 1.0} km.
Stage 1: reuse stored ll_fit for the grid points already in e2b stage-1 profile (0 = plain SP, 0.04...0.64) and compute 1.0 (new) plus the
cost matrix of the winner; stage 2 (nested PI and nested bounded SPpen) refit, K1 joint and walking as in run_eod_e2b.py."""
import json, multiprocessing as mp, os, pickle, sys, tempfile, time, shutil
HERE = os.path.dirname(os.path.abspath(__file__)); sys.argv += [] 
SHP = os.path.join(HERE, "data", "osm", "gis_osm_roads_free_1.shp")
import run_eod_e2b as B
import numpy as np
import e2b_lib as L, run_eod_e2 as M, run_eod_e2_am1 as A
GRID = (0.0, 0.04, 0.08, 0.16, 0.32, 0.64, 1.0)
def main():
    t0 = time.time(); v, cells, zones = B.prep(); nc = len(cells); cid = {c: k for k, c in enumerate(cells)}
    tr = {m: M.counts(v[(v.modo == m) & v.ajuste], cid, nc) for m in M.MODES}; te = {m: M.counts(v[(v.modo == m) & ~v.ajuste], cid, nc) for m in M.MODES}
    chosen, prof = {}, {}
    for m in M.MODES: chosen[m], prof[m], _ = pickle.load(open(os.path.join(B.DATA, f"e2b_stage1_{M.EN[m]}.pkl"), "rb"))
    pw = prof["a pie"]; fit = {0.0: pw["sp_None"]}
    for g in GRID[1:-1]: fit[g] = pw[f"sp_step_{g}"]
    G, nodes, gs = B.build_graph("a pie", cells, zones, SHP); tmp = tempfile.mkdtemp(prefix="tcb_", dir=B.DATA)
    ctx = os.path.join(tmp, "ctx.pkl"); pickle.dump(dict(G=G, nodes=nodes, Ttr=tr["a pie"], modo="a pie", tmp=tmp), open(ctx, "wb"))
    with mp.get_context("spawn").Pool(2, initializer=L.init, initargs=(ctx,)) as pool:
        s, r = pool.apply((L.task1), ((("sp_step", 1.0),),)) if False else pool.map(L.task1, [("sp_step", 1.0)])[0]
    fit[1.0] = r["ll_fit"]; print("fit by grid", fit, flush=True)
    win = max(fit, key=fit.get); print("winner", win, fit[win], flush=True)
    if win == 1.0: path, beta = r["path"], r["beta"]
    elif win == 0.0: path, beta = chosen["a pie"]["SP"]["path"], chosen["a pie"]["SP"]["beta_single"]
    else:
        with mp.get_context("spawn").Pool(1, initializer=L.init, initargs=(ctx,)) as pool: s, r2 = pool.map(L.task1, [("sp_step", win)])[0]
        path, beta = r2["path"], r2["beta"]
    dst = os.path.join(B.DATA, f"tcbounded_walk_step_{win}.npy"); shutil.copy(path, dst)
    ch = {m: {k: dict(c) for k, c in chosen[m].items()} for m in M.MODES}
    old = ch["a pie"]["SPpen"]; ch["a pie"]["SPpen"] = {"kind": "sp_step", "param": win, "ll_fit": fit[win], "beta_single": beta, "path": dst}
    Ttr = [tr[m] for m in M.MODES]; Tte = [te[m] for m in M.MODES]
    dp = os.path.join(tempfile.gettempdir(), "tcb_stage2.pkl"); pickle.dump(dict(chosen=ch, Ttr=Ttr, Tte=Tte), open(dp, "wb"))
    PO, res = {}, {}
    with mp.get_context("spawn").Pool(2, initializer=M._init2, initargs=(dp,)) as pool:
        for key, info, po in pool.imap_unordered(M.stage2_one, [("PI", "nested"), ("SPpen", "nested"), ("SP", "nested")]):
            res[key] = info; PO[key] = po
    rng = np.random.default_rng(0); idx = [rng.integers(0, nc, nc) for _ in range(1000)]; wall = sum(Tte[k].sum(1) for k in range(3))
    def boot(a, b, mode=None):
        dd = PO[a]["joint"] - PO[b]["joint"] if mode is None else PO[a]["joint_m"][mode] - PO[b]["joint_m"][mode]; w = wall if mode is None else Tte[mode].sum(1)
        bs = [dd[i].sum() / max(w[i].sum(), 1) for i in idx]; return {"gain": float(dd.sum() / w.sum()), "CI95": [float(x) for x in np.percentile(bs, [2.5, 97.5])]}
    pi, sp_, sp0 = ("PI", "nested"), ("SPpen", "nested"), ("SP", "nested")
    comps = {"K1 joint PI - bounded SPpen": boot(pi, sp_), **{f"K1 {M.EN[M.MODES[k]]} PI - bounded SPpen": boot(pi, sp_, k) for k in range(3)},
             "bounded SPpen - SP (joint)": boot(sp_, sp0), "PI - SP (joint)": boot(pi, sp0),
             **{f"PI - SP ({M.EN[M.MODES[k]]})": boot(pi, sp0, k) for k in range(3)},
             **{f"bounded SPpen - SP ({M.EN[M.MODES[k]]})": boot(sp_, sp0, k) for k in range(3)}}
    out = {"grid": GRID, "ll_fit_by_grid": {str(k): x for k, x in fit.items()}, "winner": win, "old_SPpen": {k: old[k] for k in ("kind", "param", "ll_fit")},
           "ll_test": {f"{k[0]}/{k[1]}": {kk: res[k][kk] for kk in ("ll_test", "ll_test_by_mode")} for k in res}, "comparisons": comps, "seconds": round(time.time() - t0)}
    json.dump(out, open(os.path.join(HERE, "res_tc_bounded.json"), "w"), indent=1, default=float); print(json.dumps(out, indent=1, default=float))
if __name__ == "__main__":
    main()
