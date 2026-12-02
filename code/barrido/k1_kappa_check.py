"""k1_theta_check.py - does extending the PI theta grid downward (1/16 ... 1/2; the K1 stage-1 grid started at 1) change K1?
Per city: compute PI cost matrices at the new thetas for each mode, redo the stage-1 choice of PI on the fit half
(old profile + new thetas), and if any mode's choice changes, refit nested PI and nested SPpen (stage 2) and recompute K1 (PI - SPpen, joint test LL per trip).
    python k1_theta_check.py conc|tc|seattle        (needs the city's stage-1 caches; outputs res_k1_theta_<city>.json)"""
import json, multiprocessing as mp, os, pickle, sys, tempfile, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); F = os.path.join(HERE, "..")
city = sys.argv[1]; PROCS = int(os.environ.get("PROCS", "4"))
NEW = (1 / 16, 1 / 8, 1 / 4, 1 / 2)
TMP = tempfile.mkdtemp(prefix=f"k1chk_{city}_"); os.environ["E2_TMP"] = TMP
SHP = {"conc": os.path.expanduser(os.environ.get("EOD_ROOT", "~/eod_data") + "/data/osm/raw/chile-250101-free-shp/gis_osm_roads_free_1.shp"),
       "tc": os.path.join(F, "twin_cities", "data", "osm", "gis_osm_roads_free_1.shp"), "seattle": os.path.join(F, "twin_cities", "data", "osm_wa", "gis_osm_roads_free_1.shp")}[city]
bb = os.path.join(F, "codigo", "bluebikes"); gc = os.path.join(F, "gran_concepcion"); tc = os.path.join(F, "twin_cities"); se = os.path.join(F, "seattle")
sys.path[:0] = {"conc": [gc, bb], "tc": [tc, gc, bb], "seattle": [se, tc, gc, bb]}[city]
import run_eod as E
import run_eod_e2 as M
import run_eod_e2_am1 as A
MODES, EN = M.MODES, M.EN
if city == "conc":
    v, cells, _ = M.prep(); zones = None
    tr, te, chosen, prof = pickle.load(open(os.path.join(gc, "e2_stage1.pkl"), "rb"))
    build = lambda m: M.build_graph(m, cells, SHP); INIT, TASK = M._init, M.task1
    PUB = os.path.join(gc, "res_eod_e2.json")
else:
    if city == "tc":
        import run_eod_e2b as B; v, cells, zones = B.prep(); DATA = B.DATA; PUB = os.path.join(tc, "res_e2b.json")
    else:
        import run_eod_e2c as C; B = C.B; v, cells, zones = C.prep(); DATA = C.DATA; PUB = os.path.join(se, "res_e2c.json")
    import e2b_lib as L
    cid = {c: k for k, c in enumerate(cells)}; nc = len(cells)
    tr = {m: M.counts(v[(v.modo == m) & v.ajuste], cid, nc) for m in MODES}; te = {m: M.counts(v[(v.modo == m) & ~v.ajuste], cid, nc) for m in MODES}
    chosen, prof = {}, {}
    for m in MODES: chosen[m], prof[m], _ = pickle.load(open(os.path.join(DATA, f"e2b_stage1_{EN[m]}.pkl"), "rb"))
    build = lambda m: B.build_graph(m, cells, zones, SHP)[:2]; INIT, TASK = L.init, L.task1
nc = len(cells); cid = {c: k for k, c in enumerate(cells)}
if city == "conc": tr = {m: M.counts(v[(v.modo == m) & v.ajuste], cid, nc) for m in MODES}; te = {m: M.counts(v[(v.modo == m) & ~v.ajuste], cid, nc) for m in MODES}


def main():
    t0 = time.time(); report = {}; changed = False
    for m in MODES:
        G, nodes = build(m); ctx = os.path.join(TMP, "ctx.pkl")
        pickle.dump(dict(G=G, nodes=nodes, Ttr=tr[m], modo=m, tmp=TMP), open(ctx, "wb"))
        res = {}
        with mp.get_context("spawn").Pool(PROCS, initializer=INIT, initargs=(ctx,)) as pool:
            for s, r in pool.imap_unordered(TASK, [("pi", th) for th in NEW]):
                res[s[1]] = r; print(f"[{city}/{EN[m]}] theta {s[1]}: fit {r['ll_fit']:.4f} beta {r['beta']:.3f} ({time.time()-t0:.0f}s)", flush=True)
        old = chosen[m]["PI"]; best_th = max(res, key=lambda t: res[t]["ll_fit"])
        pis = {k: x for k, x in prof[m].items() if k.startswith("pi_")}
        report[EN[m]] = {"old_PI": {"theta": old["param"], "ll_fit": old["ll_fit"]}, "new": {str(t): {"ll_fit": r["ll_fit"], "beta": r["beta"]} for t, r in res.items()},
                         "old_profile_pi": pis, "choice_changes": bool(res[best_th]["ll_fit"] > old["ll_fit"]), "best_new_theta": best_th}
        if res[best_th]["ll_fit"] > old["ll_fit"]:
            changed = True; dst = os.path.join(TMP, f"keep_{EN[m]}_pi_{best_th}.npy"); os.replace(res[best_th]["path"], dst)
            chosen[m] = {**chosen[m], "PI": {"kind": "pi", "param": best_th, "ll_fit": res[best_th]["ll_fit"], "beta_single": res[best_th]["beta"], "path": dst}}
        print(f"[{city}/{EN[m]}] old PI theta {old['param']} fit {old['ll_fit']:.4f}; best new {best_th} {res[best_th]['ll_fit']:.4f}; changes={report[EN[m]]['choice_changes']}", flush=True)
    out = {"city": city, "new_thetas": NEW, "stage1": report, "any_change": changed}
    pub = json.load(open(PUB)); out["published_K1"] = pub["comparisons"]["K1 nested PI - nested SPpen"]
    if changed:
        Ttr = [tr[m] for m in MODES]; Tte = [te[m] for m in MODES]
        dpath = os.path.join(TMP, "stage2.pkl"); pickle.dump(dict(chosen=chosen, Ttr=Ttr, Tte=Tte), open(dpath, "wb"))
        PO = {}; info = {}
        with mp.get_context("spawn").Pool(2, initializer=M._init2, initargs=(dpath,)) as pool:
            for key, inf, po in pool.imap_unordered(M.stage2_one, [("PI", "nested"), ("SPpen", "nested")]):
                PO[key] = po; info[key[0]] = inf
        rng = np.random.default_rng(0); idx = [rng.integers(0, nc, nc) for _ in range(1000)]; wall = sum(Tte[k].sum(1) for k in range(3))
        def boot(mode=None):
            dd = PO[("PI", "nested")]["joint"] - PO[("SPpen", "nested")]["joint"]; w = wall
            if mode is not None: dd = PO[("PI", "nested")]["joint_m"][mode] - PO[("SPpen", "nested")]["joint_m"][mode]; w = Tte[mode].sum(1)
            bs = [dd[i].sum() / max(w[i].sum(), 1) for i in idx]; return {"gain": float(dd.sum() / w.sum()), "CI95": [float(x) for x in np.percentile(bs, [2.5, 97.5])]}
        out["K1_new"] = {"all": boot(), **{EN[MODES[k]]: boot(k) for k in range(3)}}
        out["nested_PI_test_ll"] = {"new": info["PI"]["ll_test"], "SPpen": info["SPpen"]["ll_test"]}; import numpy as _np
        def _js(o):
            if isinstance(o, dict): return {str(k): _js(v) for k, v in o.items()}
            if isinstance(o, (list, tuple)): return [_js(v) for v in o]
            if isinstance(o, _np.ndarray): return o.tolist() if o.size < 5000 else f"<array {o.shape}>"
            if isinstance(o, _np.generic): return o.item()
            return o
        out["info_full"] = _js(info); out["info_betas"] = {k: {kk: vv for kk, vv in v_.items() if kk in ("betas","mu","kappa","struct")} for k, v_ in info.items()}
        out["chosen_PI_theta"] = {EN[m]: chosen[m]["PI"]["param"] for m in MODES}
    out["seconds"] = round(time.time() - t0)
    json.dump(out, open(os.path.join(HERE, f"res_k1_kappa_{city}.json"), "w"), indent=1, default=float); print(json.dumps(out, indent=1, default=float)[:3000])


if __name__ == "__main__":
    main()
