"""run_k1_amended.py A|B  (run from gran_concepcion with feynman/.venv_gc; PROCS=2)
A: reproduce the amended-rival joint K1 (Amendment 1 chosen SPpen: walk logdeg 2.0, bike step 0.02, car step 1.28) with the original PI theta grid,
   plus the variant with PI at the extended-theta choice (walk 1/16, bike 32, car 1/16) vs the same amended SPpen.  Output res_k1_amended.json
B: refit WITHOUT implausible-speed walking trips (>7 or <1 km/h by walking-graph SP km / reported minutes) in fit AND test; walking stage 1 redone
   (PI theta grid, SP, logdeg+step with the amended grids), bike/car unchanged.  Output ../barrido/res_refit_no_implausible.json"""
import copy, json, multiprocessing as mp, os, pickle, sys, tempfile, time
import numpy as np
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gran_concepcion"); BB = os.path.join(HERE, "..", "barrido"); sys.path[:0] = [HERE, os.path.join(HERE, "..", "codigo", "bluebikes")]
os.environ["E2_TMP"] = tempfile.mkdtemp(prefix="csvp_"); TMP = os.environ["E2_TMP"]
import run_eod as E, run_eod_e2 as M, run_eod_e2_am1 as A, run_eod_robust as R
SHP = os.environ.get("CONC_ROADS_SHP", "gis_osm_roads_free_1.shp")   # OSM roads shapefile of the Concepcion/Chile extract (Geofabrik); set CONC_ROADS_SHP
if __name__ == "__main__":
    t0 = time.time(); PROCS = int(os.environ.get('PROCS','2'))
    v, cells, _ = M.prep(); nc = len(cells); cid = {c: k for k, c in enumerate(cells)}
    tr, te, chosen, prof = pickle.load(open(os.path.join(HERE, "e2_stage1.pkl"), "rb"))
    am = json.load(open(os.path.join(HERE, "res_eod_e2_am1.json")))["chosen_SPpen"]
    chosen["a pie"]["SPpen"] = {"kind": am["walk"]["kind"], "param": am["walk"]["param"], "ll_fit": am["walk"]["ll_fit"], "beta_single": am["walk"]["beta_single"], "path": os.path.join(HERE, "data", "e2am1_a_pie_sp_logdeg_2.0.npy")}
    for m in ("bici", "auto"): assert (chosen[m]["SPpen"]["kind"], chosen[m]["SPpen"]["param"]) == ((am["bike"]["kind"], am["bike"]["param"]) if m == "bici" else (am["car"]["kind"], am["car"]["param"]))
    def desc(ch): return {M.EN[m]: {k: {"kind": c["kind"], "param": c["param"], "ll_fit": c["ll_fit"]} for k, c in ch[m].items()} for m in M.MODES}
    def stage2(ch, Ttr, Tte, jobs):
        dp = os.path.join(TMP, "s2_%d.pkl" % len(os.listdir(TMP))); pickle.dump(dict(chosen=ch, Ttr=Ttr, Tte=Tte), open(dp, "wb")); PO, info = {}, {}
        with mp.get_context("spawn").Pool(PROCS, initializer=M._init2, initargs=(dp,)) as pool:
            for key, inf, po in pool.imap_unordered(M.stage2_one, jobs): PO[key] = po; info[key] = inf; print("fit", key, inf["ll_test"], round(time.time() - t0), flush=True)
        return PO, info
    rng = np.random.default_rng(0); idx = [rng.integers(0, nc, nc) for _ in range(1000)]
    def boot(PO, a, b, Tte, mode=None):
        wall = sum(T.sum(1) for T in Tte)
        dd, w = (PO[a]["joint"] - PO[b]["joint"], wall) if mode is None else (PO[a]["joint_m"][mode] - PO[b]["joint_m"][mode], Tte[mode].sum(1))
        bs = [dd[i].sum() / max(w[i].sum(), 1) for i in idx]; return {"gain": float(dd.sum() / w.sum()), "CI95": [float(x) for x in np.percentile(bs, [2.5, 97.5])], "n_test_trips": int(w.sum())}
    def k1(PO, pi, sp, Tte): return {"all": boot(PO, pi, sp, Tte), **{M.EN[M.MODES[k]]: boot(PO, pi, sp, Tte, k) for k in range(3)}}
    def mats(mode, specs, Ttr):
        G, nodes = M.build_graph(mode, cells, SHP); ctx = os.path.join(TMP, "ctx_%s.pkl" % mode.replace(" ", "_")); pickle.dump(dict(G=G, nodes=nodes, Ttr=Ttr, modo=mode), open(ctx, "wb")); out = {}
        with mp.get_context("spawn").Pool(PROCS, initializer=M._init, initargs=(ctx,)) as pool:
            for s, r in pool.imap_unordered(M.task1, specs): out[s] = r; print(f"[{mode}] {s} fit={r['ll_fit']:.4f} ({time.time()-t0:.0f}s)", flush=True)
        return out
    Ttr = [tr[m] for m in M.MODES]; Tte = [te[m] for m in M.MODES]; PI, SPp, SP = ("PI", "nested"), ("SPpen", "nested"), ("SP", "nested")
    Csp = np.load(os.path.join(HERE, "data", "e2_a_pie_sp_None.npy")).astype(float)
    w = (v.modo == "a pie"); o = v.oc.map(cid).values; d = v.dc.map(cid).values
    sp_ = np.where(w, Csp[o, d] / (v.minutos.values / 60), np.nan); bad = w & ((sp_ > 7) | (sp_ < 1)); v2 = v[~bad].copy()
    tr2 = {m: M.counts(v2[(v2.modo == m) & v2.ajuste], cid, nc) for m in M.MODES}; te2 = {m: M.counts(v2[(v2.modo == m) & ~v2.ajuste], cid, nc) for m in M.MODES}
    MS = os.environ.get("MATS_DIR", "mats") + "/"   # folder with the recomputed walking matrices (see code/review_r6/r6_mats.py)
    paths = {"SP": os.path.join(HERE, "data", "e2_a_pie_sp_None.npy"), "SPpen": MS + "a_pie_sp_logdeg_0.003906.npy", "PI": MS + "a_pie_pi_256.0.npy"}
    kinds = {"SP": ("sp", None), "SPpen": ("sp_logdeg", 0.003906), "PI": ("pi", 256.0)}
    ch = copy.deepcopy(chosen)
    for k, p in paths.items():
        C = np.load(p).astype(float); ll, _, b, _, _ = E.best({None: C}, tr2["a pie"]); print(k, "stage1 ll_fit", ll, "beta", b, flush=True)
        ch["a pie"][k] = {"kind": kinds[k][0], "param": kinds[k][1], "ll_fit": float(ll), "beta_single": float(b), "path": p}
    T2tr = [tr2[m] for m in M.MODES]; T2te = [te2[m] for m in M.MODES]
    PO, info = stage2(ch, T2tr, T2te, [PI, SPp, SP])
    out = {"setting": "cleaned strict refit (walk >7 or <1 km/h dropped, fit and test); walk SP, SPpen=logdeg 0.003906, PI theta=256 from res_refit_no_implausible.json; bike/car stored; matrices reused from k1am temp, stage-1 beta recomputed; stage 2 refit; bootstrap 1000 over origin cells seed 0",
           "chosen": desc(ch), "PI_minus_SP": k1(PO, PI, SP, T2te), "SPpen_minus_SP": k1(PO, SPp, SP, T2te), "PI_minus_SPpen": k1(PO, PI, SPp, T2te),
           "ll_test": {k[0]: i["ll_test"] for k, i in info.items()}, "ll_test_by_mode": {k[0]: i["ll_test_by_mode"] for k, i in info.items()}, "seconds": round(time.time() - t0)}
    json.dump(out, open(os.path.join(BB, "conc_strict_vs_plain.json"), "w"), indent=1, default=float); print(json.dumps(out, indent=1, default=float))
