"""refit_clean.py <conc|tc|seattle> <rule[,rule]>  (rule: strict | lenient), PROCS env (default 2). Run with feynman/.venv_gc.
Cleaned refit of the joint nested model: walking trips with implausible implied speed are dropped from BOTH fit and test halves.
  strict : >7 or <1 km/h, walking-graph SP km / reported minutes (as audit_gt5km.py / REFIT_NO_IMPLAUSIBLE.md)
  lenient: >12 or <0.5 km/h, reported distance when available (else graph distance) / reported minutes.
Walking missing/zero duration: kept.  Walking stage 1 redone on the reduced fit half (cost matrices computed once, ll_fit evaluated for every rule).
Rival grids: conc = amended family as in REFIT_NO_IMPLAUSIBLE (log-degree up to 8, step up to 10.24); tc/seattle = bounded family
(log-degree lambda<=1, per-crossing step<=1 km).  PI theta grid 1..256 (paper) and the extended 1/16..1/2 (reported if the choice changes).
Bike/car stage-1 choices unchanged (stored).  Bootstrap over origin cells, 1,000 draws, seed 0.  Output res_refit_clean_<city>_<rule>.json."""
import copy, json, multiprocessing as mp, os, pickle, sys, tempfile, time
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); F = os.path.join(HERE, "..")
CTX = {}


def _init(path):
    CTX.update(pickle.load(open(path, "rb")))


def task_multi(spec):
    """compute one cost matrix; ll_fit/beta for every rule's fit counts; save the matrix"""
    import run_eod as E
    kind, p = spec; G, nodes, Ttrs, tmp, city = CTX["G"], CTX["nodes"], CTX["Ttrs"], CTX["tmp"], CTX["city"]
    if city == "conc":
        from rsp_stable import log_zh_stable as lz
        from run_osm import dist_sp as dsp
    else:
        from e2b_lib import log_zh_chunked as lz, dist_sp_chunked as dsp
    if kind == "pi": C = -lz(G.r, G.c, G.L, G.n, nodes, p) / p
    elif kind == "sp": C = dsp(G.net(), nodes, G.n)
    elif kind == "sp_logdeg":
        deg = np.bincount(G.r, minlength=G.n); C = dsp((G.r, G.c, G.L + p * np.log(deg[G.r])), nodes, G.n)
    else: C = dsp((G.r, G.c, G.L + p), nodes, G.n)
    out = {}
    for rule, Ttr in Ttrs.items():
        ll, _, b, _, _ = E.best({None: C}, Ttr); out[rule] = {"ll_fit": float(ll), "beta": float(b)}
    path = os.path.join(tmp, f"w_{kind}_{p}.npy"); np.save(path, C.astype(np.float32))
    return spec, out, path


def main():
    city = sys.argv[1]; rules = sys.argv[2].split(","); PROCS = int(os.environ.get("PROCS", "2")); t0 = time.time()
    os.environ["E2_TMP"] = tempfile.mkdtemp(prefix=f"rc_{city}_"); TMP = os.environ["E2_TMP"]
    gc, tcd, se, bb = [os.path.join(F, x) for x in ("gran_concepcion", "twin_cities", "seattle", "codigo/bluebikes")]
    sys.path[:0] = {"conc": [gc, bb], "tc": [tcd, gc, bb], "seattle": [se, tcd, gc, bb]}[city]
    import run_eod as E, run_eod_e2 as M, run_eod_e2_am1 as A, run_eod_robust as R
    EN = M.EN; MODES = M.MODES
    if city == "conc":
        SHP = os.path.expanduser(os.environ.get("EOD_ROOT", "~/eod_data") + "/data/osm/raw/chile-250101-free-shp/gis_osm_roads_free_1.shp")
        v, cells, _ = M.prep(); zones = None; DATA = os.path.join(gc, "data"); build = lambda m: M.build_graph(m, cells, SHP)
        tr0, te0, chosen, prof = pickle.load(open(os.path.join(gc, "e2_stage1.pkl"), "rb"))
        am = json.load(open(os.path.join(gc, "res_eod_e2_am1.json")))["chosen_SPpen"]
        chosen["a pie"]["SPpen"] = {"kind": am["walk"]["kind"], "param": am["walk"]["param"], "ll_fit": 0, "beta_single": 0, "path": os.path.join(DATA, "e2am1_a_pie_sp_logdeg_2.0.npy")}
        Csp = np.load(os.path.join(DATA, "e2_a_pie_sp_None.npy")).astype(float); v["rep_km"] = v.distancia_eod_m / 1000.0
        lam = tuple(R.LAMBDAS) + A.EXTRA_LAM; mus = tuple(R.MUS) + A.EXTRA_STEP; pub = os.path.join(gc, "res_eod_e2_am1.json")
    else:
        if city == "tc":
            import run_eod_e2b as B; v, cells, zones = B.prep(); DATA = B.DATA; SHP = os.path.join(tcd, "data", "osm", "gis_osm_roads_free_1.shp")
            t = pd.read_csv(os.path.join(F, "..", "data/confirmatory/tbi_2023/5_trip.csv"), low_memory=False, encoding="utf-8-sig", usecols=["trip_id", "duration_minutes"]).drop_duplicates("trip_id")
            v["minutos"] = v.trip_id.map(t.set_index("trip_id")["duration_minutes"])
        else:
            import run_eod_e2c as C; B = C.B; v, cells, zones = C.prep(); DATA = C.DATA; SHP = os.path.join(tcd, "..", "seattle", "..", "twin_cities", "data", "osm_wa", "gis_osm_roads_free_1.shp")
            t = pd.read_csv(os.path.join(F, "..", "data/confirmatory/psrc_2017_2023/trips.csv"), low_memory=False, usecols=["trip_id", "travel_time", "depart_time_timestamp", "arrival_time_timestamp"]).drop_duplicates("trip_id")
            t["ts_min"] = (pd.to_datetime(t.arrival_time_timestamp, errors="coerce") - pd.to_datetime(t.depart_time_timestamp, errors="coerce")).dt.total_seconds() / 60
            t["dur"] = t.travel_time.where(t.travel_time > 0, t.ts_min); v["minutos"] = v.trip_id.map(t.set_index("trip_id")["dur"])
        import e2b_lib as L
        build = lambda m: B.build_graph(m, cells, zones, SHP)[:2]
        chosen, prof = {}, {}
        for m in MODES: chosen[m], prof[m], _ = pickle.load(open(os.path.join(DATA, f"e2b_stage1_{EN[m]}.pkl"), "rb"))
        Csp = np.load(os.path.join(DATA, "e2b_a_pie_sp_None.npy")).astype(float); v["rep_km"] = v.distance_miles * 1.609344
        lam = tuple(x for x in tuple(R.LAMBDAS) + A.EXTRA_LAM if x <= 1.0); mus = (0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.0); pub = os.path.join(tcd if city == "tc" else se, "res_e2b.json" if city == "tc" else "res_e2c.json")
    for m in MODES:      # stored stage-1 pickles hold absolute paths of the machine that made them: re-point to this checkout's data folder
        for k_ in chosen[m]: chosen[m][k_]["path"] = os.path.join(DATA, os.path.basename(chosen[m][k_]["path"]))
    nc = len(cells); cid = {c: k for k, c in enumerate(cells)}
    w = (v.modo == "a pie") & (v.oc != v.dc); o = v.oc.map(cid).values; d = v.dc.map(cid).values
    gk = np.where(w, Csp[o, d], np.nan); hrs = v.minutos.values / 60.0; ok = w & (v.minutos.values > 0)
    s_strict = np.where(ok, gk / hrs, np.nan); rk = np.where(v.rep_km.values > 0, v.rep_km.values, gk); s_len = np.where(ok, rk / hrs, np.nan)
    BAD = {"strict": w & ((s_strict > 7) | (s_strict < 1)), "lenient": w & ((s_len > 12) | (s_len < 0.5))}
    drop = {r: {"fit": int((BAD[r] & v.ajuste).sum()), "test": int((BAD[r] & ~v.ajuste).sum())} for r in rules}
    wfit = int(((v.modo == "a pie") & v.ajuste).sum()); wtest = int(((v.modo == "a pie") & ~v.ajuste).sum()); print("walk fit/test", wfit, wtest, "dropped", drop, flush=True)
    cnt = lambda df, m: M.counts(df[(df.modo == m)], cid, nc)
    TR = {r: {m: cnt(v[~BAD[r] & v.ajuste], m) for m in MODES} for r in rules}; TE = {r: {m: cnt(v[~BAD[r] & ~v.ajuste], m) for m in MODES} for r in rules}
    G, nodes = build("a pie"); ctx = os.path.join(TMP, "ctx.pkl"); pickle.dump(dict(G=G, nodes=nodes, Ttrs={r: TR[r]["a pie"] for r in rules}, tmp=TMP, city=city), open(ctx, "wb"))
    specs = [("pi", th) for th in tuple(R.THETAS[::-1]) + (0.0625, 0.125, 0.25, 0.5)] + [("sp", None)] + [("sp_logdeg", x) for x in lam] + [("sp_step", x) for x in mus]
    print(f"{city}: {G.n} nodes, {len(specs)} walking specs", flush=True); res = {}
    with mp.get_context("spawn").Pool(PROCS, initializer=_init, initargs=(ctx,)) as pool:
        for s, r, p in pool.imap_unordered(task_multi, specs): res[s] = (r, p); print("done", s, {k: round(x["ll_fit"], 4) for k, x in r.items()}, round(time.time() - t0), flush=True)
    json.dump({f"{k[0]}_{k[1]}": {r: x for r, x in v_[0].items()} for k, v_ in res.items()}, open(os.path.join(HERE, f"profile_walk_{city}.json"), "w"))
    pub_d = json.load(open(pub)); RNG = np.random.default_rng(0); idx = [RNG.integers(0, nc, nc) for _ in range(1000)]
    for rule in rules:
        best = lambda f: max(((s, r[0][rule], r[1]) for s, r in res.items() if f(s)), key=lambda t: t[1]["ll_fit"])
        mk = lambda t: {"kind": t[0][0], "param": t[0][1], "ll_fit": t[1]["ll_fit"], "beta_single": t[1]["beta"], "path": t[2]}
        ch = copy.deepcopy(chosen); ch["a pie"]["SP"] = mk(best(lambda s: s[0] == "sp")); ch["a pie"]["SPpen"] = mk(best(lambda s: s[0] in ("sp_logdeg", "sp_step")))
        ch["a pie"]["PI"] = mk(best(lambda s: s[0] == "pi" and s[1] in R.THETAS)); piext = mk(best(lambda s: s[0] == "pi"))
        Ttr = [TR[rule][m] for m in MODES]; Tte = [TE[rule][m] for m in MODES]
        def stage2(chx, jobs):
            dp = os.path.join(TMP, "s2_%d.pkl" % len(os.listdir(TMP))); pickle.dump(dict(chosen=chx, Ttr=Ttr, Tte=Tte), open(dp, "wb")); PO, info = {}, {}
            with mp.get_context("spawn").Pool(PROCS, initializer=M._init2, initargs=(dp,)) as pool:
                for key, inf, po in pool.imap_unordered(M.stage2_one, jobs): PO[key] = po; info[key] = inf; print(rule, "fit", key, round(inf["ll_test"], 4), round(time.time() - t0), flush=True)
            return PO, info
        PO, info = stage2(ch, [("PI", "nested"), ("SPpen", "nested"), ("SP", "nested")])
        wall = sum(T.sum(1) for T in Tte)
        def boot(a, b, mode=None):
            dd, ww = (a["joint"] - b["joint"], wall) if mode is None else (a["joint_m"][mode] - b["joint_m"][mode], Tte[mode].sum(1))
            bs = [dd[i].sum() / max(ww[i].sum(), 1) for i in idx]; return {"gain": float(dd.sum() / ww.sum()), "CI95": [float(x) for x in np.percentile(bs, [2.5, 97.5])], "n_test_trips": int(ww.sum())}
        k1 = lambda a, b: {"all": boot(a, b), **{EN[MODES[k]]: boot(a, b, k) for k in range(3)}}
        out = {"city": city, "rule": rule, "walking_trips": {"fit_before": wfit, "test_before": wtest, "dropped_fit": drop[rule]["fit"], "dropped_test": drop[rule]["test"]},
               "chosen": {EN[m]: {k: {"kind": c["kind"], "param": c["param"], "ll_fit": c["ll_fit"]} for k, c in ch[m].items()} for m in MODES},
               "K1_PI_minus_SPpen": k1(PO[("PI", "nested")], PO[("SPpen", "nested")]), "SPpen_minus_SP": k1(PO[("SPpen", "nested")], PO[("SP", "nested")]), "PI_minus_SP": k1(PO[("PI", "nested")], PO[("SP", "nested")]),
               "ll_test": {k[0]: i["ll_test"] for k, i in info.items()}, "published_all_data_K1": pub_d["comparisons"].get("K1 nested PI - nested SPpen", pub_d["comparisons"].get("K1 nested PI - nested SPpen (extended grids)"))}
        if (piext["kind"], piext["param"]) != (ch["a pie"]["PI"]["kind"], ch["a pie"]["PI"]["param"]):
            che = copy.deepcopy(ch); che["a pie"]["PI"] = piext; PO2, i2 = stage2(che, [("PI", "nested")]); PO2[("SPpen", "nested")] = PO[("SPpen", "nested")]
            out["PI_extended_theta"] = {"walk_theta": piext["param"], "K1": k1(PO2[("PI", "nested")], PO2[("SPpen", "nested")]), "ll_test": i2[("PI", "nested")]["ll_test"]}
        out["seconds"] = round(time.time() - t0); json.dump(out, open(os.path.join(HERE, f"res_refit_clean_{city}_{rule}.json"), "w"), indent=1, default=float); print(json.dumps(out, indent=1, default=float), flush=True)


if __name__ == "__main__":
    main()
