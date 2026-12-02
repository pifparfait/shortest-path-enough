"""run_k1_amended.py A|B  (run from gran_concepcion with feynman/.venv_gc; PROCS=2)
A: reproduce the amended-rival joint K1 (Amendment 1 chosen SPpen: walk logdeg 2.0, bike step 0.02, car step 1.28) with the original PI theta grid,
   plus the variant with PI at the extended-theta choice (walk 1/16, bike 32, car 1/16) vs the same amended SPpen.  Output res_k1_amended.json
B: refit WITHOUT implausible-speed walking trips (>7 or <1 km/h by walking-graph SP km / reported minutes) in fit AND test; walking stage 1 redone
   (PI theta grid, SP, logdeg+step with the amended grids), bike/car unchanged.  Output ../barrido/res_refit_no_implausible.json"""
import copy, json, multiprocessing as mp, os, pickle, sys, tempfile, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); BB = os.path.join(HERE, "..", "barrido"); sys.path[:0] = [HERE, os.path.join(HERE, "..", "codigo", "bluebikes")]
os.environ["E2_TMP"] = tempfile.mkdtemp(prefix="k1am_"); TMP = os.environ["E2_TMP"]
import run_eod as E, run_eod_e2 as M, run_eod_e2_am1 as A, run_eod_robust as R
SHP = os.path.expanduser(os.environ.get("EOD_ROOT", "~/eod_data") + "/data/osm/raw/chile-250101-free-shp/gis_osm_roads_free_1.shp")
if __name__ == "__main__":
    which = sys.argv[1]; t0 = time.time(); PROCS = int(os.environ.get("PROCS", "2"))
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
    if which == "A":
        out = {"setting_A1": "amended rival (Amendment 1) + original PI theta grid", "chosen_A1": desc(chosen)}
        PO, info = stage2(chosen, Ttr, Tte, [PI, SPp, SP])
        out["A1"] = {"K1": k1(PO, PI, SPp, Tte), "SPpen_minus_SP": boot(PO, SPp, SP, Tte), "PI_minus_SP": boot(PO, PI, SP, Tte), "ll_test": {f"{k[0]}": i["ll_test"] for k, i in info.items()}}
        ch2 = copy.deepcopy(chosen)
        for m in ("a pie", "auto"):
            r = mats(m, [("pi", 0.0625)], tr[m])[("pi", 0.0625)]; dst = os.path.join(TMP, f"keep_{m.replace(' ', '_')}_pi_0.0625.npy"); os.replace(r["path"], dst)
            ch2[m]["PI"] = {"kind": "pi", "param": 0.0625, "ll_fit": r["ll_fit"], "beta_single": r["beta"], "path": dst}
        PO2, info2 = stage2(ch2, Ttr, Tte, [PI]); PO2[SPp] = PO[SPp]
        out["chosen_A2"] = desc(ch2); out["A2"] = {"note": "PI at extended-theta choice (walk 1/16, bike 32, car 1/16) vs the amended SPpen of A1", "K1": k1(PO2, PI, SPp, Tte), "PI_ll_test": info2[PI]["ll_test"]}
        out["seconds"] = round(time.time() - t0); json.dump(out, open(os.path.join(HERE, "res_k1_amended.json"), "w"), indent=1, default=float); print(json.dumps(out, indent=1, default=float))
    else:
        Csp = np.load(os.path.join(HERE, "data", "e2_a_pie_sp_None.npy")).astype(float)
        w = (v.modo == "a pie"); o = v.oc.map(cid).values; d = v.dc.map(cid).values
        sp_ = np.where(w, Csp[o, d] / (v.minutos.values / 60), np.nan); bad = w & ((sp_ > 7) | (sp_ < 1)); v2 = v[~bad].copy()
        dropped = {"fit": int((bad & v.ajuste).sum()), "test": int((bad & ~v.ajuste).sum()), "walk_fit_before": int((w & v.ajuste).sum()), "walk_test_before": int((w & ~v.ajuste).sum())}
        tr2 = {m: M.counts(v2[(v2.modo == m) & v2.ajuste], cid, nc) for m in M.MODES}; te2 = {m: M.counts(v2[(v2.modo == m) & ~v2.ajuste], cid, nc) for m in M.MODES}
        specs = [("pi", th) for th in tuple(R.THETAS) + (0.0625, 0.125, 0.25, 0.5)] + [("sp", None)] + [("sp_logdeg", x) for x in tuple(R.LAMBDAS) + A.EXTRA_LAM] + [("sp_step", x) for x in tuple(R.MUS) + A.EXTRA_STEP]
        res = mats("a pie", specs, tr2["a pie"]); best = lambda f: max(((s, r) for s, r in res.items() if f(s)), key=lambda t: t[1]["ll_fit"])
        ch = copy.deepcopy(chosen); ch_ext = None
        def mk(s, r): return {"kind": s[0], "param": s[1], "ll_fit": r["ll_fit"], "beta_single": r["beta"], "path": r["path"]}
        ch["a pie"]["SP"] = mk(*best(lambda s: s[0] == "sp")); ch["a pie"]["SPpen"] = mk(*best(lambda s: s[0] in ("sp_logdeg", "sp_step"))); ch["a pie"]["PI"] = mk(*best(lambda s: s[0] == "pi" and s[1] in R.THETAS))
        ch_ext = copy.deepcopy(ch); ch_ext["a pie"]["PI"] = mk(*best(lambda s: s[0] == "pi"))
        T2tr = [tr2[m] for m in M.MODES]; T2te = [te2[m] for m in M.MODES]
        PO, info = stage2(ch, T2tr, T2te, [PI, SPp, SP]); PO_e, info_e = stage2(ch_ext, T2tr, T2te, [PI]); PO_e[SPp] = PO[SPp]
        out = {"dropped_implausible_walking_trips": dropped, "rule": "walking SP km (walking graph, e2_a_pie_sp_None) / reported minutes: >7 or <1 km/h; missing minutes kept (none missing)",
               "chosen_orig_PI_grid": desc(ch), "chosen_ext_PI": desc(ch_ext)["walk"]["PI"], "K1_PIorig": k1(PO, PI, SPp, T2te), "SPpen_minus_SP": boot(PO, SPp, SP, T2te), "PI_minus_SP": boot(PO, PI, SP, T2te),
               "K1_PIext": k1(PO_e, PI, SPp, T2te), "ll_test": {k[0]: i["ll_test"] for k, i in info.items()}, "seconds": round(time.time() - t0)}
        json.dump(out, open(os.path.join(BB, "res_refit_no_implausible.json"), "w"), indent=1, default=float); print(json.dumps(out, indent=1, default=float))
