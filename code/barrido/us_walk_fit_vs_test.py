"""us_walk_fit_vs_test.py <tc|seattle> <TMPDIR with w_*.npy> -- Job A diagnostics (read-only on stored results; writes us_walk_fit_vs_test_<city>.json).
Faithful version (bike/car use the same impedance family k as in refit_clean; walking-only swap variant kept in *_walkonly.json). Re-runs ONLY the joint stage 2 (nested) for walking impedances SP / SPpen / PI (chosen by refit_clean, per rule) on the same cleaned fit/test halves,
re-using the stored walking cost matrices (w_*.npy in the refit_clean temp dir) and the stored bike/car stage-1 choices. No stage-1 refit, no network recomputation.
Reports (walking trips only): stage-1 single-mode dest ll per trip (fit/test), joint-model walking ll per trip on test split into destination and mode parts,
and the decomposition by SP walking-distance bin. Run with feynman/.venv_gc."""
import copy, json, os, pickle, sys, time
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); F = os.path.join(HERE, "..")
city, TMPD = sys.argv[1], sys.argv[2]
gc, tcd, se, bb = [os.path.join(F, x) for x in ("gran_concepcion", "twin_cities", "seattle", "codigo/bluebikes")]
sys.path[:0] = {"tc": [tcd, gc, bb], "seattle": [se, tcd, gc, bb]}[city]
import run_eod as E, run_eod_e2 as M, run_eod_robust as R
EN = M.EN; MODES = M.MODES
if city == "tc":
    import run_eod_e2b as B; v, cells, zones = B.prep(); DATA = B.DATA
    t = pd.read_csv(os.path.join(F, "..", "data/confirmatory/tbi_2023/5_trip.csv"), low_memory=False, encoding="utf-8-sig", usecols=["trip_id", "duration_minutes"]).drop_duplicates("trip_id")
    v["minutos"] = v.trip_id.map(t.set_index("trip_id")["duration_minutes"])
else:
    import run_eod_e2c as C; B = C.B; v, cells, zones = C.prep(); DATA = C.DATA
    t = pd.read_csv(os.path.join(F, "..", "data/confirmatory/psrc_2017_2023/trips.csv"), low_memory=False, usecols=["trip_id", "travel_time", "depart_time_timestamp", "arrival_time_timestamp"]).drop_duplicates("trip_id")
    t["ts_min"] = (pd.to_datetime(t.arrival_time_timestamp, errors="coerce") - pd.to_datetime(t.depart_time_timestamp, errors="coerce")).dt.total_seconds() / 60
    t["dur"] = t.travel_time.where(t.travel_time > 0, t.ts_min); v["minutos"] = v.trip_id.map(t.set_index("trip_id")["dur"])
chosen0 = {}
for m in MODES:
    chosen0[m], _, _ = pickle.load(open(os.path.join(DATA, f"e2b_stage1_{EN[m]}.pkl"), "rb"))
    for k_ in chosen0[m]: chosen0[m][k_]["path"] = os.path.join(DATA, os.path.basename(chosen0[m][k_]["path"]))
Csp = np.load(os.path.join(DATA, "e2b_a_pie_sp_None.npy")).astype(float); v["rep_km"] = v.distance_miles * 1.609344
nc = len(cells); cid = {c: k for k, c in enumerate(cells)}
w = (v.modo == "a pie") & (v.oc != v.dc); o = v.oc.map(cid).values; d = v.dc.map(cid).values
gk = np.where(w, Csp[o, d], np.nan); hrs = v.minutos.values / 60.0; ok = w & (v.minutos.values > 0)
s_strict = np.where(ok, gk / hrs, np.nan); rk = np.where(v.rep_km.values > 0, v.rep_km.values, gk); s_len = np.where(ok, rk / hrs, np.nan)
BAD = {"strict": w & ((s_strict > 7) | (s_strict < 1)), "lenient": w & ((s_len > 12) | (s_len < 0.5))}
cnt = lambda df, m: M.counts(df[(df.modo == m)], cid, nc)
out = {"city": city, "n_cells": nc, "raw_walk_trips_intrazonal": int(((v.modo == "a pie") & (v.oc == v.dc)).sum()), "rules": {}}
BINS = [0, 0.25, 0.5, 1.0, 2.0, 1e9]
for rule in ("strict", "lenient"):
    res = json.load(open(os.path.join(HERE, f"res_refit_clean_{city}_{rule}.json")))
    TR = [cnt(v[~BAD[rule] & v.ajuste], m) for m in MODES]; TE = [cnt(v[~BAD[rule] & ~v.ajuste], m) for m in MODES]
    ch = copy.deepcopy(chosen0); imps = {}
    for k in ("SP", "SPpen", "PI"):
        c = res["chosen"]["walk"][k]; p = c["param"]; nm = f"w_{c['kind']}_{p}.npy"
        imps[k] = (c["kind"], p, os.path.join(TMPD, nm))
    if "PI_extended_theta" in res: imps["PI_ext"] = ("pi", res["PI_extended_theta"]["walk_theta"], os.path.join(TMPD, f"w_pi_{res['PI_extended_theta']['walk_theta']}.npy"))
    # distance bin of every cell (SP graph km)
    binid = np.digitize(Csp, BINS[1:-1]); Tw_te, Tw_tr = TE[0], TR[0]
    r = {"n_walk_fit": int(Tw_tr.sum()), "n_walk_test": int(Tw_te.sum()),
         "test_trips_by_SPkm_bin": {f"{BINS[i]}-{BINS[i+1]}": int(Tw_te[binid == i].sum()) for i in range(len(BINS) - 1)},
         "test_trips_SPkm_lt_0.1": int(Tw_te[Csp < 0.1].sum()), "offdiag_pairs_SPkm_lt_0.1": int(((Csp < 0.1).sum() - nc)), "imp": {}}
    for k, (kind, p, path) in imps.items():
        if k != "PI_ext": pass
        t0 = time.time(); Cw = np.load(path).astype(float); Cw = np.where(np.isfinite(Cw), Cw, 1e3)
        # stage 1 (single mode, destination choice among walking trips, FIT half only): beta/A fitted on fit counts; test dest ll with fitted beta/A
        ll_fit, _, b, A, Cc = E.best({None: Cw}, Tw_tr)
        Pt = E.probs(Cc, A, b); lt = E.ll_per_origin(Pt, Tw_te).sum() / Tw_te.sum()
        # joint stage 2: nested with this walking impedance (other modes as stored)
        Cs = [Cw] + [np.where(np.isfinite(x), x, 1e3) for x in M.load(ch, "SP")[1:]] if False else None
        chx = copy.deepcopy(ch); chx["a pie"]["PI" if k == "PI_ext" else k] = {"path": path, "kind": kind, "param": p}
        Cs = M.load(chx, "PI" if k == "PI_ext" else k)  # faithful: bike/car also use the impedance variant k (as refit_clean stage 2)
        info, th, Aj = M.fit_nested(Cs, TR, None, f"{city}/{rule}/{k}", hess=False)
        lPd, lPm = M.nested_pred(th, Aj, Cs, None)
        cell_d = Tw_te * np.where(Tw_te > 0, lPd, 0); cell_m = Tw_te * np.where(Tw_te > 0, lPm[0], 0)
        # fit-half joint walking ll as well
        fd = Tw_tr * np.where(Tw_tr > 0, lPd, 0); fm = Tw_tr * np.where(Tw_tr > 0, lPm[0], 0)
        n = Tw_te.sum(); nf = Tw_tr.sum()
        r["imp"][k] = {"kind": kind, "param": p, "stage1_ll_fit_per_walk_trip": float(ll_fit), "stage1_ll_test_per_walk_trip": float(lt), "stage1_beta": float(b),
                       "joint_theta": dict(zip(info["names"], info["theta"])), "joint_ll_fit_all_trips": info["ll_fit"],
                       "joint_walk_fit": {"dest": float(fd.sum() / nf), "mode": float(fm.sum() / nf), "joint": float((fd + fm).sum() / nf)},
                       "joint_walk_test": {"dest": float(cell_d.sum() / n), "mode": float(cell_m.sum() / n), "joint": float((cell_d + cell_m).sum() / n)},
                       "joint_walk_test_by_bin": {f"{BINS[i]}-{BINS[i+1]}": {"n": int(Tw_te[binid == i].sum()), "dest_sum": float(cell_d[binid == i].sum()), "mode_sum": float(cell_m[binid == i].sum())} for i in range(len(BINS) - 1)},
                       "cost_median_km_test_trips": float(np.median(np.repeat(Cw[Tw_te > 0], Tw_te[Tw_te > 0].astype(int)))),
                       "secs": round(time.time() - t0)}
        print(city, rule, k, json.dumps({x: r["imp"][k][x] for x in ("stage1_ll_fit_per_walk_trip", "stage1_ll_test_per_walk_trip", "joint_walk_test")}), flush=True)
    out["rules"][rule] = r
    json.dump(out, open(os.path.join(HERE, f"us_walk_fit_vs_test_{city}.json"), "w"), indent=1, default=float)
