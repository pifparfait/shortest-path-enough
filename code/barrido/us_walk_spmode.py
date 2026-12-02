"""us_walk_spmode.py <tc|seattle|conc> <strict|lenient> [TMPD]   (feynman/.venv_gc; only adds files; writes us_walk_spmode_<city>_<rule>.json)
Tests the 'mode-scale mismatch' explanation of the negative US walking contrasts.
Joint destination+mode nested model, refit in stage 2 only, stored matrices reused (same cleaned fit/test halves and stage-1 parameters as refit_clean.py).
Variants (impedance variant k in SP, SPpen, PI):
  base : stored model (M.fit_nested), every term uses variant k's costs for all three modes  -> must reproduce stored contrasts.
  v1   : MODE term for walking = plain SP walking cost with its own linear beta_w; DESTINATION term (logsum over modes) uses variant k's walking cost with a separate
         walking coefficient beta_wd; bike/car use variant k's costs (shared betas) in both terms.
  v2   : as v1 but bike and car also use plain SP in both terms (isolation: only the walking destination impedance differs across k).
Parameters (v1/v2): asc_bike, asc_car, beta_w (mode term, SP), beta_wd (destination logsum), beta_b, beta_c, mu.
  Mode:  P(m|o,d) = softmax_m(asc_m - beta_m * Cm_m),  asc_walk=0, walking Cm = SP.
  Dest:  P(d|o)  ∝ A_d exp(mu * logsumexp_m(asc_m - beta_m' * Cd_m)), with beta_w' = beta_wd and Cd_walk = variant k walking cost; A_d by the same fixed point as the stored code.
Bootstrap: 1,000 draws over origin cells, rng seed 0, same as refit_clean.py."""
import copy, json, os, pickle, sys, time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
HERE = os.path.dirname(os.path.abspath(__file__)); F = os.path.join(HERE, "..")
city, rule = sys.argv[1], sys.argv[2]
TMPD = sys.argv[3] if len(sys.argv) > 3 else {"tc": os.path.join(os.environ.get("MATS_DIR", "mats"), "tc"), "seattle": os.path.join(os.environ.get("MATS_DIR", "mats"), "seattle")}.get(city)   # cleaned-refit walking matrices (code/review_r6/r6_mats.py)
gc, tcd, se, bb = [os.path.join(F, x) for x in ("gran_concepcion", "twin_cities", "seattle", "codigo/bluebikes")]
sys.path[:0] = {"conc": [gc, bb], "tc": [tcd, gc, bb], "seattle": [se, tcd, gc, bb]}[city]
import run_eod as E, run_eod_e2 as M, run_eod_robust as R
EN = M.EN; MODES = M.MODES
if city == "conc":
    v, cells, _ = M.prep(); DATA = os.path.join(gc, "data")
    tr0, te0, chosen0, prof = pickle.load(open(os.path.join(gc, "e2_stage1.pkl"), "rb"))
    am = json.load(open(os.path.join(gc, "res_eod_e2_am1.json")))["chosen_SPpen"]
    chosen0["a pie"]["SPpen"] = {"kind": am["walk"]["kind"], "param": am["walk"]["param"], "ll_fit": 0, "beta_single": 0, "path": os.path.join(DATA, "e2am1_a_pie_sp_logdeg_2.0.npy")}
    MS = os.environ.get("MATS_DIR", "mats") + "/"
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
if city == "conc":      # as conc_strict_vs_plain.py: walks >7 or <1 km/h by SP km / reported minutes dropped (fit and test)
    sp_ = np.where(w, Csp[o, d] / hrs, np.nan); bad = w & ((sp_ > 7) | (sp_ < 1)); assert rule == "strict"
else:
    s_strict = np.where(ok, gk / hrs, np.nan); rk = np.where(v.rep_km.values > 0, v.rep_km.values, gk); s_len = np.where(ok, rk / hrs, np.nan)
    bad = {"strict": w & ((s_strict > 7) | (s_strict < 1)), "lenient": w & ((s_len > 12) | (s_len < 0.5))}[rule]
cnt = lambda df, m: M.counts(df[(df.modo == m)], cid, nc)
TR = [cnt(v[~bad & v.ajuste], m) for m in MODES]; TE = [cnt(v[~bad & ~v.ajuste], m) for m in MODES]
# walking variants (stage-1 chosen parameters as in the stored runs)
imps = {}
if city == "conc":
    imps = {"SP": ("sp", None, os.path.join(DATA, "e2_a_pie_sp_None.npy")), "SPpen": ("sp_logdeg", 0.003906, MS + "a_pie_sp_logdeg_0.003906.npy"), "PI": ("pi", 256.0, MS + "a_pie_pi_256.0.npy")}
else:
    res = json.load(open(os.path.join(HERE, f"res_refit_clean_{city}_{rule}.json")))
    for k in ("SP", "SPpen", "PI"):
        c = res["chosen"]["walk"][k]; p = c["param"]; imps[k] = (c["kind"], p, os.path.join(TMPD, f"w_{c['kind']}_{p}.npy"))
    # stored stage-1 choices for bike/car in this refit (res json 'chosen') coincide with the e2b pickles; assert
    for m in ("bike", "car"):
        mm = {"bike": "bici", "car": "auto"}[m]
        for k in ("SP", "SPpen", "PI"): assert (res["chosen"][m][k]["kind"], res["chosen"][m][k]["param"]) == (chosen0[mm][k]["kind"], chosen0[mm][k]["param"])
CW = {k: np.where(np.isfinite(np.load(p).astype(float)), np.load(p).astype(float), 1e3) for k, (_, _, p) in imps.items()}
CWsp = CW["SP"]


def chfor(k):
    chx = copy.deepcopy(chosen0); kind, p, path = imps[k]; chx["a pie"][k] = {"path": path, "kind": kind, "param": p}; return chx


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


def fit_split(Cm, Cd, T, label):
    Ttot = T[0] + T[1] + T[2]; ntr = Ttot.sum(); Dj = Ttot.sum(0) + E.ALPHA
    th = np.array([-2.0, -1.0, 1.0, 1.0, 1.0, 0.5, 0.5]); bnds = [(-30, 30), (-30, 30), (0, 10), (0, 10), (0, 10), (0, 10), (1e-3, 1.0)]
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


rng = np.random.default_rng(0); idx = [rng.integers(0, nc, nc) for _ in range(1000)]
wall = sum(T.sum(1) for T in TE)


def boot(a, b, mode=None):
    dd, ww = (a["joint"] - b["joint"], wall) if mode is None else (a["joint_m"][mode] - b["joint_m"][mode], TE[mode].sum(1))
    bs = [dd[i].sum() / max(ww[i].sum(), 1) for i in idx]; return {"gain": float(dd.sum() / ww.sum()), "CI95": [float(x) for x in np.percentile(bs, [2.5, 97.5])], "n_test_trips": int(ww.sum())}


k1 = lambda a, b: {"all": boot(a, b), **{EN[MODES[k]]: boot(a, b, k) for k in range(3)}}
summ = lambda po, T: {"all": float(po["joint"].sum() / sum(x.sum() for x in T)), "dest": float(po["dest"].sum() / sum(x.sum() for x in T)), "mode": float(po["mode"].sum() / sum(x.sum() for x in T)),
                      **{EN[MODES[k]]: float(po["joint_m"][k].sum() / T[k].sum()) for k in range(3)}}
out = {"city": city, "rule": rule, "imp": {k: {"kind": a, "param": b} for k, (a, b, _) in imps.items()}, "n_trips_fit": [int(x.sum()) for x in TR], "n_trips_test": [int(x.sum()) for x in TE], "variants": {}}
PO = {}; t0 = time.time()
SUF = os.environ.get("SPMODE_SUFFIX", "")
for var in os.environ.get("SPMODE_VARS", "base,v1,v2").split(","):
    PO[var] = {}; out["variants"][var] = {"ll_test": {}, "ll_fit": {}, "theta": {}}
    for k in ("SP", "SPpen", "PI"):
        if var == "base":
            Cs = M.load(chfor(k), k); info, th, A = M.fit_nested(Cs, TR, None, f"{city}/{rule}/base/{k}", hess=False); lPd, lPm = M.nested_pred(th, A, Cs, None); names = info["names"]
        else:
            Cvar = M.load(chfor(k), k); CdW = CW[k]
            Cm = [CWsp] + ([Cvar[1], Cvar[2]] if var == "v1" else [M.load(chfor("SP"), "SP")[1], M.load(chfor("SP"), "SP")[2]])
            Cd = [CdW] + Cm[1:]
            th, A, llf = fit_split(Cm, Cd, TR, f"{city}/{rule}/{var}/{k}"); lPd, lPm = split_pred(th, A, Cm, Cd)
            names = ["asc_bike", "asc_car", "beta_w_mode(SP)", "beta_w_dest", "beta_bike", "beta_car", "mu"]; th = th.tolist()
        po = M.per_origin(lPd, lPm, TE); pf = M.per_origin(lPd, lPm, TR); PO[var][k] = po
        out["variants"][var]["ll_test"][k] = summ(po, TE); out["variants"][var]["ll_fit"][k] = summ(pf, TR)
        out["variants"][var]["theta"][k] = dict(zip(names, th if isinstance(th, list) else list(th)))
        print(city, rule, var, k, json.dumps(out["variants"][var]["ll_test"][k]), round(time.time() - t0), flush=True)
    out["variants"][var]["K1_PI_minus_SPpen"] = k1(PO[var]["PI"], PO[var]["SPpen"]); out["variants"][var]["PI_minus_SP"] = k1(PO[var]["PI"], PO[var]["SP"]); out["variants"][var]["SPpen_minus_SP"] = k1(PO[var]["SPpen"], PO[var]["SP"])
    json.dump(out, open(os.path.join(HERE, f"us_walk_spmode_{city}_{rule}{SUF}.json"), "w"), indent=1, default=float)
out["seconds"] = round(time.time() - t0); json.dump(out, open(os.path.join(HERE, f"us_walk_spmode_{city}_{rule}{SUF}.json"), "w"), indent=1, default=float)
