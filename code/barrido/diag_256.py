"""diag_256.py: PI at theta=256 vs penalised SP (lambda=1/256, grid value 0.003906) vs plain SP, same walking graph / nodes / OD pairs (Concepcion)."""
import json, multiprocessing as mp, os, pickle, sys, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); GC = os.path.join(HERE, "..", "gran_concepcion"); sys.path[:0] = [GC, os.path.join(HERE, "..", "codigo", "bluebikes")]
os.environ["E2_TMP"] = tempfile.mkdtemp(prefix="d256_")
import run_eod as E, run_eod_e2 as M, run_eod_robust as R
SHP = os.path.expanduser(os.environ.get("EOD_ROOT", "~/eod_data") + "/data/osm/raw/chile-250101-free-shp/gis_osm_roads_free_1.shp")
if __name__ == "__main__":
    v, cells, _ = M.prep(); nc = len(cells); cid = {c: k for k, c in enumerate(cells)}
    tr, te, chosen, prof = pickle.load(open(os.path.join(GC, "e2_stage1.pkl"), "rb"))
    G, nodes = M.build_graph("a pie", cells, SHP); ctx = os.path.join(os.environ["E2_TMP"], "ctx.pkl"); pickle.dump(dict(G=G, nodes=nodes, Ttr=tr["a pie"], modo="a pie"), open(ctx, "wb"))
    specs = [("pi", 256.0), ("sp_logdeg", 1 / 256), ("sp_logdeg", 0.003906), ("sp", None)]; res = {}
    with mp.get_context("spawn").Pool(2, initializer=M._init, initargs=(ctx,)) as pool:
        for s, r in pool.imap_unordered(M.task1, specs): res[s] = r; print(s, r["ll_fit"], flush=True)
    C = {s: np.load(r["path"]).astype(float) for s, r in res.items()}; PI = C[("pi", 256.0)]; L1 = C[("sp_logdeg", 1 / 256)]; L2 = C[("sp_logdeg", 0.003906)]; SP = C[("sp", None)]
    off = ~np.eye(nc, dtype=bool); fin = off & np.isfinite(PI) & np.isfinite(L1) & np.isfinite(SP)
    w = (te["a pie"] + tr["a pie"]); wm = fin & (w > 0)
    def st(a, b, m):
        d = np.abs(a - b)[m]; return {"n_pairs": int(m.sum()), "max": float(d.max()), "mean": float(d.mean()), "p99": float(np.percentile(d, 99)), "median": float(np.median(d))}
    def sg(a, b, m): d = (a - b)[m]; return {"mean_signed": float(d.mean()), "min": float(d.min()), "max": float(d.max())}
    out = {"lambda_grid_in_protocol": list(R.LAMBDAS), "graph_nodes": int(G.n), "n_cells": nc,
           "all_pairs": {"PI256_vs_SPpen(1/256)": st(PI, L1, fin), "PI256_vs_SPpen(0.003906)": st(PI, L2, fin), "PI256_vs_SP": st(PI, SP, fin), "SPpen(1/256)_vs_SP": st(L1, SP, fin), "signed PI256 - SPpen(1/256)": sg(PI, L1, fin)},
           "observed_walking_pairs": {"PI256_vs_SPpen(1/256)": st(PI, L1, wm), "PI256_vs_SP": st(PI, SP, wm), "SPpen(1/256)_vs_SP": st(L1, SP, wm), "signed PI256 - SPpen(1/256)": sg(PI, L1, wm)},
           "dist_km_quantiles_SP_all_pairs": [float(x) for x in np.percentile(SP[fin], [50, 90, 99])], "ll_fit_original_fit_half": {f"{k[0]}_{k[1]}": r["ll_fit"] for k, r in res.items()}}
    json.dump(out, open(os.path.join(HERE, "diag_256.json"), "w"), indent=1); print(json.dumps(out, indent=1))
