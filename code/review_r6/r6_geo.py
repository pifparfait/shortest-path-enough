"""r6_geo.py <conc|tc|seattle>   R6 step 4: cleaned joint model with an implausible-walk rule that does NOT use the network shortest-path distance of the chosen destination.
RULE (fixed before running): a walking trip is dropped (fit and test halves) if its geodesic (haversine) origin-destination speed, geodesic distance / reported duration, is > 7 km/h or < 0.5 km/h.
Geodesic distance: Concepcion = straight line between the recorded trip endpoints (EOD coordinates); Twin Cities and Seattle = straight line between the origin and destination zone centroids (the surveys record only the zone).
Trips without a positive reported duration are kept. Stage 1 (walking) and stage 2 are REFIT on the cleaned fit half exactly as in barrido/refit_clean.py + us_walk_spmode.py (same candidate grids, same criterion);
bike and car stage-1 choices are those of the stored runs (only walking trips are removed). Reports PI - plain SP and PI - SP* (nested rival) in panels A (v1) and B (v2), total and by mode, with the decomposition
log P(d,m|o) = log P(m|o) + log P(d|m,o), origin-zone bootstrap (1,000 draws, seed 0), and the share of walking trips dropped (also for the strict and lenient rules for comparison)."""
import copy, json, os, pickle, sys, time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
HERE = os.path.dirname(os.path.abspath(__file__)); F = os.path.join(HERE, ".."); BAR = os.path.join(F, "barrido"); R6M = os.environ["R6MATS"]
city = sys.argv[1]; rule = "geo"
gc, tcd, se, bb = [os.path.join(F, x) for x in ("gran_concepcion", "twin_cities", "seattle", "codigo/bluebikes")]
sys.path[:0] = {"conc": [gc, bb], "tc": [tcd, gc, bb], "seattle": [se, tcd, gc, bb]}[city]
import run_eod as E, run_eod_e2 as M, run_eod_robust as R
EN = M.EN; MODES = M.MODES
if city == "conc":
    v, cells, _ = M.prep(); DATA = os.path.join(gc, "data")
    tr0, te0, chosen0, prof = pickle.load(open(os.path.join(gc, "e2_stage1.pkl"), "rb"))
    am = json.load(open(os.path.join(gc, "res_eod_e2_am1.json")))["chosen_SPpen"]
    chosen0["a pie"]["SPpen"] = {"kind": am["walk"]["kind"], "param": am["walk"]["param"], "ll_fit": 0, "beta_single": 0, "path": os.path.join(DATA, "e2am1_a_pie_sp_logdeg_2.0.npy")}
    MS = os.path.join(R6M, "conc") + "/"
    Csp = np.load(os.path.join(DATA, "e2_a_pie_sp_None.npy")).astype(float)
else:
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
    for m in MODES: chosen0[m], _, _ = pickle.load(open(os.path.join(DATA, f"e2b_stage1_{EN[m]}.pkl"), "rb"))
    Csp = np.load(os.path.join(DATA, "e2b_a_pie_sp_None.npy")).astype(float); v["rep_km"] = v.distance_miles * 1.609344
for m in MODES:
    for k_ in chosen0[m]: chosen0[m][k_]["path"] = os.path.join(DATA, os.path.basename(chosen0[m][k_]["path"]))
nc = len(cells); cid = {c: k for k, c in enumerate(cells)}
w = (v.modo == "a pie") & (v.oc != v.dc); o = v.oc.map(cid).values; d = v.dc.map(cid).values
gk = np.where(w, Csp[o, d], np.nan); hrs = v.minutos.values / 60.0; ok = w & (v.minutos.values > 0)
def hav(la1, lo1, la2, lo2):
    p = np.pi / 180; a = np.sin((la2 - la1) * p / 2) ** 2 + np.cos(la1 * p) * np.cos(la2 * p) * np.sin((lo2 - lo1) * p / 2) ** 2; return 12742.0 * np.arcsin(np.sqrt(a))
if city == "conc": geo = hav(v.olat.values, v.olng.values, v.dlat.values, v.dlng.values)
else:
    zl = zones.lat.reindex(v.oc.values).values, zones.lng.reindex(v.oc.values).values, zones.lat.reindex(v.dc.values).values, zones.lng.reindex(v.dc.values).values; geo = hav(*zl)
with np.errstate(divide="ignore", invalid="ignore"): sg = np.where(ok, geo / hrs, np.nan)
bad = w & ((sg > 7) | (sg < 0.5))
with np.errstate(divide="ignore", invalid="ignore"):                       # shares dropped under the existing rules, for comparison
    if city == "conc": spx = np.where(w, Csp[o, d] / hrs, np.nan); bad_strict = w & ((spx > 7) | (spx < 1)); bad_len = None
    else:
        s_strict = np.where(ok, gk / hrs, np.nan); rk = np.where(v.rep_km.values > 0, v.rep_km.values, gk); s_len = np.where(ok, rk / hrs, np.nan)
        bad_strict = w & ((s_strict > 7) | (s_strict < 1)); bad_len = w & ((s_len > 12) | (s_len < 0.5))
SHARES = {"geodesic_rule": float(bad.sum() / w.sum()), "strict_rule_existing": float(bad_strict.sum() / w.sum()), "lenient_rule_existing": (None if bad_len is None else float(bad_len.sum() / w.sum())),
          "walking_trips_total": int(w.sum()), "dropped_geodesic": int(bad.sum()), "geodesic_dropped_that_strict_keeps": int((bad & ~bad_strict).sum()), "strict_dropped_that_geodesic_keeps": int((bad_strict & ~bad).sum())}
print("shares", SHARES, flush=True)
cnt = lambda df, m: M.counts(df[(df.modo == m)], cid, nc)
TR = [cnt(v[~bad & v.ajuste], m) for m in MODES]; TE = [cnt(v[~bad & ~v.ajuste], m) for m in MODES]
# ---- stage 1 for walking on the cleaned fit half (candidates and criterion of barrido/refit_clean.py)
import scipy.sparse as sp_
import run_eod_e2_am1 as AM1
sys.path.insert(0, os.path.join(F, "review_r5")); import r5_common as R5
if city == "conc":
    from rsp_stable import log_zh_stable as lz
    from run_osm import dist_sp as dsp
    E.leer_vias = lambda shp, bbox: R5._read_shp(shp, bbox)
    G, nodes = M.build_graph("a pie", cells, R5.SHP)
    lam = tuple(R.LAMBDAS) + AM1.EXTRA_LAM; mus = tuple(R.MUS) + AM1.EXTRA_STEP
else:
    import red_tc as RT
    from e2b_lib import log_zh_chunked as lz, dist_sp_chunked as dsp
    RT.leer_vias = lambda shp, bbox: R5._read_shp(shp, bbox)
    SHP = os.path.join(tcd, "data", "osm" if city == "tc" else "osm_wa", "gis_osm_roads_free_1.shp"); G, nodes = B.build_graph("a pie", cells, zones, SHP)[:2]
    lam = tuple(x for x in tuple(R.LAMBDAS) + AM1.EXTRA_LAM if x <= 1.0); mus = (0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.0)
specs = [("pi", th) for th in R.THETAS[::-1]] + [("sp", None)] + [("sp_logdeg", x) for x in lam] + [("sp_step", x) for x in mus]
GD = os.path.join(R6M, "geo_" + city); os.makedirs(GD, exist_ok=True); S1 = {}
for kind, p in specs:
    path = os.path.join(GD, f"w_{kind}_{p}.npy")
    if not os.path.exists(path):
        t0 = time.time()
        if kind == "pi": Cm_ = -lz(G.r, G.c, G.L, G.n, nodes, p) / p
        elif kind == "sp": Cm_ = dsp(G.net(), nodes, G.n)
        elif kind == "sp_logdeg": deg_ = np.bincount(G.r, minlength=G.n); Cm_ = dsp((G.r, G.c, G.L + p * np.log(deg_[G.r])), nodes, G.n)
        else: Cm_ = dsp((G.r, G.c, G.L + p), nodes, G.n)
        np.save(path, Cm_.astype(np.float32)); print("matrix", kind, p, f"{time.time()-t0:.0f}s", flush=True)
    C_ = np.load(path).astype(float); ll_, _, b_, _, _ = E.best({None: C_}, TR[0]); S1[(kind, p)] = (float(ll_), float(b_), path)
best = lambda kinds: max(((k, x) for k, x in S1.items() if k[0] in kinds), key=lambda t: t[1][0])
(k_sp, x_sp), (k_pen, x_pen), (k_pi, x_pi) = best(("sp",)), best(("sp_logdeg", "sp_step")), best(("pi",))
imps = {"SP": (k_sp[0], k_sp[1], x_sp[2]), "SPpen": (k_pen[0], k_pen[1], x_pen[2]), "PI": (k_pi[0], k_pi[1], x_pi[2])}
STAR_WALK = "SPpen" if x_pen[0] > x_sp[0] else "SP"; imps["SPstar"] = imps[STAR_WALK]
print("stage 1 (walking, cleaned fit half):", {k: (a, b) for k, (a, b, _) in imps.items()}, "SP* walking =", STAR_WALK, {"ll_fit_SP": x_sp[0], "ll_fit_best_pen": x_pen[0]}, flush=True)
CW = {k: np.where(np.isfinite(np.load(p).astype(float)), np.load(p).astype(float), 1e3) for k, (_, _, p) in imps.items()}
CWsp = CW["SP"]


def chfor(k):
    k = "SPpen" if k == "SPstar" else k; chx = copy.deepcopy(chosen0); kind, p, path = imps[k]; chx["a pie"][k] = {"path": path, "kind": kind, "param": p}; return chx


# ---- split model: mode term costs Cm, destination term costs Cd, separate walking beta in the destination term
def split_terms(th, Cm, Cd):
    asc = (0.0, th[0], th[1]); bm = (th[2], th[4], th[5]); bd = (th[3], th[4], th[5]); mu = th[6]
    Vm = [asc[k] - bm[k] * Cm[k] for k in range(3)]; Vd = [asc[k] - bd[k] * Cd[k] for k in range(3)]
    return Vm, logsumexp(np.stack(Vm), axis=0), mu * logsumexp(np.stack(Vd), axis=0)


def split_ll(th, Cm, Cd, T, logA):
    Vm, Sm, MS_ = split_terms(th, Cm, Cd)
    L = logA[None, :] + MS_; np.fill_diagonal(L, -np.inf); lse = logsumexp(L, axis=1)
    Ttot = T[0] + T[1] + T[2]; ll = (Ttot * np.where(Ttot > 0, L - lse[:, None], 0.0)).sum()
    for k in range(3): ll += (T[k] * (Vm[k] - Sm)).sum()
    return ll


def split_conc(th, Cm, Cd, T, Dj, A0=None):
    A = M.fixed_point(split_terms(th, Cm, Cd)[2], (T[0] + T[1] + T[2]).sum(1), Dj, A0, 300)
    return split_ll(th, Cm, Cd, T, np.log(A)), A


def fit_split(Cm, Cd, T, label, th0=None):
    Ttot = T[0] + T[1] + T[2]; ntr = Ttot.sum(); Dj = Ttot.sum(0) + E.ALPHA
    th = (np.array(th0, float) if th0 is not None else np.array([-2.0, -1.0, 1.0, 1.0, 1.0, 0.5, 0.5])); bnds = [(-30, 30), (-30, 30), (0, 10), (0, 10), (0, 10), (0, 10), (1e-3, 1.0)]
    A = None; prev = -np.inf
    for it in range(30):
        ll0, A = split_conc(th, Cm, Cd, T, Dj, A); logA = np.log(A)
        r = minimize(lambda x: -split_ll(x, Cm, Cd, T, logA) / ntr, th, method="L-BFGS-B", bounds=bnds); th = r.x
        ll1, A = split_conc(th, Cm, Cd, T, Dj, A); print(f"  [{label}] outer {it} ll/trip={ll1/ntr:.6f}", flush=True)
        if abs(ll1 - prev) / ntr < 1e-7: break
        prev = ll1
    return th, A, float(ll1 / ntr)


def split_pred(th, A, Cm, Cd):
    Vm, Sm, MS_ = split_terms(th, Cm, Cd); L = np.log(A)[None, :] + MS_; np.fill_diagonal(L, -np.inf)
    return L - logsumexp(L, axis=1)[:, None], [Vm[k] - Sm for k in range(3)]



# ======================================================================= R6 analysis (stage 2 refit on the cleaned halves)
ntest = [int(T.sum()) for T in TE]; wall = sum(T.sum(1) for T in TE)
rng = np.random.default_rng(0); IDX = np.stack([rng.integers(0, nc, nc) for _ in range(1000)])
SPb = M.load(chfor("SP"), "SP")


def comps(lPd, lPm, T):
    J = [lPd + lPm[m] for m in range(3)]; LM = [logsumexp(J[m], axis=1) for m in range(3)]
    jm = [(T[m] * np.where(T[m] > 0, J[m], 0)).sum(1) for m in range(3)]
    mm = [np.where(T[m].sum(1) > 0, T[m].sum(1) * LM[m], 0.0) for m in range(3)]
    dm = [jm[m] - mm[m] for m in range(3)]
    return {"joint": sum(jm), "mode": sum(mm), "dest": sum(dm), "joint_m": jm, "mode_m": mm, "dest_m": dm}


def gain(dd, ww):
    bs = dd[IDX].sum(1) / np.maximum(ww[IDX].sum(1), 1)
    return {"gain": float(dd.sum() / ww.sum()), "CI95": [float(x) for x in np.percentile(bs, [2.5, 97.5])]}, bs


def contrast(ca, cb):
    out = {}; draws = None
    for key, nm in (("joint", "total"), ("mode", "mode_part_log_P(m|o)"), ("dest", "dest_part_log_P(d|m,o)")):
        g, bs = gain(ca[key] - cb[key], wall); out[nm] = g
        if key == "joint": draws = bs
    out["by_mode"] = {}
    for m in range(3):
        wm = TE[m].sum(1); r = {}
        for key, nm in (("joint_m", "joint"), ("mode_m", "mode_part"), ("dest_m", "dest_part")): r[nm] = gain(ca[key][m] - cb[key][m], wm)[0]
        out["by_mode"][EN[MODES[m]]] = r
    return out, draws


# warm start (optimiser start only; the objective and the optimum are unchanged): stage-2 parameters of the stored strict-rule runs
WARM = {}
if os.environ.get("R6_WARM"):
    for suf in ("", "_v2"):
        fn_ = os.path.join(BAR, f"us_walk_spmode_{city}_strict{suf}.json")
        if os.path.exists(fn_):
            for var_, vv_ in json.load(open(fn_))["variants"].items():
                if var_ in ("v1", "v2"):
                    for k_, th_ in vv_["theta"].items(): WARM[(var_, k_)] = [th_[n] for n in ["asc_bike", "asc_car", "beta_w_mode(SP)", "beta_w_dest", "beta_bike", "beta_car", "mu"]]
KS = ["SP", "SPpen", "PI"] + (["SPstar"] if STAR_WALK == "SP" else [])
res = {"city": city, "rule": "geodesic speed > 7 or < 0.5 km/h (fit and test)", "shares_walking_dropped": SHARES, "n_test_trips": ntest, "n_fit_trips": [int(x.sum()) for x in TR],
       "stage1_walking": {f"{k[0]}_{k[1]}": {"ll_fit": a, "beta": b} for k, (a, b, _) in S1.items()}, "stage1_choice": {k: {"kind": a, "param": b} for k, (a, b, _) in imps.items()}, "SP_star_walking": STAR_WALK,
       "SP_star_bike_car": "SPpen (stored stage-1: best penalised beats plain SP on the fit half for bike and car in all cities)", "theta": {}, "ll_test": {}, "panels": {}, "tost": {}}
COMP = {}
for var in ("v1", "v2"):
    COMP[var] = {}; res["theta"][var] = {}; res["ll_test"][var] = {}
    for k in KS:
        Cvar = M.load(chfor(k), k)
        Cm = [CWsp] + ([Cvar[1], Cvar[2]] if var == "v1" else [SPb[1], SPb[2]]); Cd = [CW[k]] + Cm[1:]
        th, A, llf = fit_split(Cm, Cd, TR, f"{city}/geo/{var}/{k}", WARM.get((var, 'SPpen' if k == 'SPstar' else k))); lPd, lPm = split_pred(th, A, Cm, Cd)
        COMP[var][k] = comps(lPd, lPm, TE); res["theta"][var][k] = dict(zip(["asc_bike", "asc_car", "beta_w_mode(SP)", "beta_w_dest", "beta_bike", "beta_car", "mu"], [float(x) for x in th]))
        res["ll_test"][var][k] = float(COMP[var][k]["joint"].sum() / sum(ntest)); print(city, var, k, res["ll_test"][var][k], flush=True)
    star = "SPstar" if "SPstar" in KS else "SPpen"; res["panels"][var] = {}
    for nm, (a, b) in {"PI - plain SP": ("PI", "SP"), "PI - SP* (nested rival)": ("PI", star), "SP* - plain SP": (star, "SP")}.items():
        res["panels"][var][nm], dr = contrast(COMP[var][a], COMP[var][b])
        if nm == "PI - plain SP":
            q = np.percentile(dr, [5, 95]); res["tost"][var] = {"gain": res["panels"][var][nm]["total"]["gain"], "CI90": [float(q[0]), float(q[1])], "smallest_equivalence_margin": float(max(abs(q[0]), abs(q[1]))), "equivalent_at_0.01": bool(q[0] > -0.01 and q[1] < 0.01)}
    json.dump(res, open(os.path.join(HERE, f"r6_{city}_geo.json"), "w"), indent=1, default=float)
print("done", city)
