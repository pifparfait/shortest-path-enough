"""conc_car_bounded.py -- Job B. Concepcion, strict-cleaned walking trips (as res_refit_no_implausible.json), but the CAR penalised rival is re-selected on the
fit half under the a-priori bound used in the US cities (log-degree weight <= 1; per-crossing step <= 1 km; grid 0.005..0.64 and 1.0 km) instead of the amended 1.28 km.
Refits ONLY: car stage 1 (bounded grid) and the joint stage 2 (nested; PI, SPpen, SP). Walking choices (SP; SPpen logdeg 0.003906; PI theta 256) = those of
res_refit_no_implausible.json, re-using the stored walking cost matrices (refit_clean temp dir given as argv[1]); bike SPpen (step 0.02) and all SP/PI car/bike choices unchanged.
Run from feynman/gran_concepcion with feynman/.venv_gc, PROCS=2.  Output res_conc_car_bounded.json (in barrido)."""
import copy, json, multiprocessing as mp, os, pickle, sys, tempfile, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); GC = os.path.join(HERE, "..", "gran_concepcion")
sys.path[:0] = [GC, os.path.join(GC, "..", "codigo", "bluebikes")]
os.environ["E2_TMP"] = tempfile.mkdtemp(prefix="concbound_"); TMP = os.environ["E2_TMP"]
import run_eod as E, run_eod_e2 as M, run_eod_e2_am1 as A, run_eod_robust as R
SHP = os.environ.get("CONC_ROADS_SHP", "gis_osm_roads_free_1.shp")   # OSM roads shapefile of the Concepcion/Chile extract (Geofabrik); set CONC_ROADS_SHP
WTMP = sys.argv[1]
if __name__ == "__main__":
    t0 = time.time(); PROCS = int(os.environ.get("PROCS", "2"))
    v, cells, _ = M.prep(); nc = len(cells); cid = {c: k for k, c in enumerate(cells)}
    tr, te, chosen, prof = pickle.load(open(os.path.join(GC, "e2_stage1.pkl"), "rb"))
    for m in M.MODES:
        for k_ in chosen[m]: chosen[m][k_]["path"] = os.path.join(GC, "data", os.path.basename(chosen[m][k_]["path"]))
    prev = json.load(open(os.path.join(HERE, "res_refit_no_implausible.json")))
    chw = prev["chosen_orig_PI_grid"]["walk"]
    for k in ("SP", "SPpen", "PI"):
        c = chw[k]; chosen["a pie"][k] = {"kind": c["kind"], "param": c["param"], "ll_fit": c["ll_fit"], "beta_single": 0, "path": os.path.join(WTMP, f"w_{c['kind']}_{c['param']}.npy")}
        assert os.path.exists(chosen["a pie"][k]["path"]), chosen["a pie"][k]["path"]
    Csp = np.load(os.path.join(GC, "data", "e2_a_pie_sp_None.npy")).astype(float)
    w = (v.modo == "a pie"); o = v.oc.map(cid).values; d = v.dc.map(cid).values
    sp_ = np.where(w, Csp[o, d] / (v.minutos.values / 60), np.nan); bad = w & ((sp_ > 7) | (sp_ < 1)); v2 = v[~bad].copy()
    assert int((bad & v.ajuste).sum()) == prev["dropped_implausible_walking_trips"]["fit"]
    tr2 = {m: M.counts(v2[(v2.modo == m) & v2.ajuste], cid, nc) for m in M.MODES}; te2 = {m: M.counts(v2[(v2.modo == m) & ~v2.ajuste], cid, nc) for m in M.MODES}
    T2tr = [tr2[m] for m in M.MODES]; T2te = [te2[m] for m in M.MODES]
    # car stage 1, bounded family
    lam = tuple(x for x in tuple(R.LAMBDAS) + A.EXTRA_LAM if x <= 1.0); mus = (0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.0)
    specs = [("sp_logdeg", x) for x in lam] + [("sp_step", x) for x in mus]
    G, nodes = M.build_graph("auto", cells, SHP); ctx = os.path.join(TMP, "ctx_auto.pkl"); pickle.dump(dict(G=G, nodes=nodes, Ttr=tr2["auto"], modo="auto"), open(ctx, "wb")); res = {}
    with mp.get_context("spawn").Pool(PROCS, initializer=M._init, initargs=(ctx,)) as pool:
        for s, r in pool.imap_unordered(M.task1, specs): res[s] = r; print(f"[auto] {s} fit={r['ll_fit']:.4f} ({time.time()-t0:.0f}s)", flush=True)
    s_best, r_best = max(res.items(), key=lambda t: t[1]["ll_fit"])
    car_prev = prev["chosen_orig_PI_grid"]["car"]["SPpen"]
    ch = copy.deepcopy(chosen); ch["auto"]["SPpen"] = {"kind": s_best[0], "param": s_best[1], "ll_fit": r_best["ll_fit"], "beta_single": r_best["beta"], "path": r_best["path"]}
    print("car SPpen bounded choice", s_best, r_best["ll_fit"], "vs amended", car_prev, flush=True)
    dp = os.path.join(TMP, "s2.pkl"); pickle.dump(dict(chosen=ch, Ttr=T2tr, Tte=T2te), open(dp, "wb")); PO, info = {}, {}
    jobs = [("PI", "nested"), ("SPpen", "nested"), ("SP", "nested")]
    with mp.get_context("spawn").Pool(PROCS, initializer=M._init2, initargs=(dp,)) as pool:
        for key, inf, po in pool.imap_unordered(M.stage2_one, jobs): PO[key] = po; info[key] = inf; print("fit", key, inf["ll_test"], round(time.time() - t0), flush=True)
    rng = np.random.default_rng(0); idx = [rng.integers(0, nc, nc) for _ in range(1000)]
    def boot(a, b, mode=None):
        wall = sum(T.sum(1) for T in T2te)
        dd, ww = (PO[a]["joint"] - PO[b]["joint"], wall) if mode is None else (PO[a]["joint_m"][mode] - PO[b]["joint_m"][mode], T2te[mode].sum(1))
        bs = [dd[i].sum() / max(ww[i].sum(), 1) for i in idx]; return {"gain": float(dd.sum() / ww.sum()), "CI95": [float(x) for x in np.percentile(bs, [2.5, 97.5])], "n_test_trips": int(ww.sum())}
    k1 = lambda a, b: {"all": boot(a, b), **{M.EN[M.MODES[k]]: boot(a, b, k) for k in range(3)}}
    PI, SPp, SP = ("PI", "nested"), ("SPpen", "nested"), ("SP", "nested")
    out = {"rule": prev["rule"], "bounded_family": {"logdeg": list(lam), "step_km": list(mus)},
           "car_stage1_profile": {f"{k[0]}_{k[1]}": r["ll_fit"] for k, r in res.items()}, "car_SPpen_bounded": {"kind": s_best[0], "param": s_best[1], "ll_fit": r_best["ll_fit"]},
           "car_SPpen_amended_ref": car_prev, "car_SP_ll_fit": prev["chosen_orig_PI_grid"]["car"]["SP"]["ll_fit"], "car_PI": prev["chosen_orig_PI_grid"]["car"]["PI"],
           "K1_PI_minus_SPpen": k1(PI, SPp), "SPpen_minus_SP": k1(SPp, SP), "PI_minus_SP": k1(PI, SP),
           "ll_test": {k[0]: i["ll_test"] for k, i in info.items()}, "reference_no_implausible": {"K1": prev["K1_PIorig"], "SPpen_minus_SP": prev["SPpen_minus_SP"], "PI_minus_SP": prev["PI_minus_SP"], "ll_test": prev["ll_test"]},
           "seconds": round(time.time() - t0)}
    json.dump(out, open(os.path.join(HERE, "res_conc_car_bounded.json"), "w"), indent=1, default=float); print(json.dumps(out, indent=1, default=float), flush=True)
