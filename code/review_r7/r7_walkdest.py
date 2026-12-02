"""r7_walkdest.py <conc|tc|seattle>: R7 P0.3 (derived from review_r6/r6_decomp.py; same stored parameters and matrices; R6MATS points to the walking matrices)."""
"""r6_decomp.py <conc|tc|seattle> [rule=strict]   R6 steps 1-3. Reuses the stored stage-2 parameters of barrido/us_walk_spmode_<city>_<rule>.json (variants v1 = panel A, v2 = panel B; SP, SPpen, PI),
rebuilds the predicted probabilities (A_d by fixed point at the stored theta), checks that the stored test log-likelihoods and PI - plain SP contrasts are reproduced, and reports:
 - the nested rival SP* (best of plain SP and all penalised candidates on the FIT half by the stage-1 criterion; see R6_RESULTS.md: SP* = SPpen in every city x mode),
 - PI - SP and PI - SP* (total and by mode) with the same origin-zone bootstrap (1,000 draws, seed 0),
 - the decomposition  log P(d,m|o) = log P(m|o) + log P(d|m,o)  of every contrast, total and by mode,
 - TOST equivalence for the panel-B total PI - plain SP (bootstrap draws saved).
Walking matrices that were stored in deleted temp folders were recomputed with r6_mats.py (matrices dir: env R6MATS)."""
import copy, json, os, pickle, sys, time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
HERE = os.path.dirname(os.path.abspath(__file__)); F = os.path.join(HERE, ".."); BAR = os.path.join(F, "barrido"); R6M = os.environ["R6MATS"]
city = sys.argv[1]; rule = sys.argv[2] if len(sys.argv) > 2 else "strict"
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
    imps = {"SP": ("sp", None, os.path.join(DATA, "e2_a_pie_sp_None.npy")), "SPpen": ("sp_logdeg", 0.003906, MS + "w_sp_logdeg_0.003906.npy"), "PI": ("pi", 256.0, MS + "w_pi_256.0.npy")}
else:
    Csp_path = os.path.join(DATA, "e2b_a_pie_sp_None.npy")
    res = json.load(open(os.path.join(BAR, f"res_refit_clean_{city}_{rule}.json")))
    for k in ("SP", "SPpen", "PI"):
        c = res["chosen"]["walk"][k]; p = c["param"]; imps[k] = (c["kind"], p, (Csp_path if k == "SP" else os.path.join(R6M, city, f"w_{c['kind']}_{p}.npy")))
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



# ======================================================================= R6 analysis
TH_NAMES = ["asc_bike", "asc_car", "beta_w_mode(SP)", "beta_w_dest", "beta_bike", "beta_car", "mu"]
stored = {}
for suf in ("", "_v2"):
    fn = os.path.join(BAR, f"us_walk_spmode_{city}_{rule}{suf}.json")
    if os.path.exists(fn): stored.update(json.load(open(fn))["variants"])
Ttr_tot = TR[0] + TR[1] + TR[2]; DJ = Ttr_tot.sum(0) + E.ALPHA
SPb = M.load(chfor("SP"), "SP")
ntest = [int(T.sum()) for T in TE]; wall = sum(T.sum(1) for T in TE)
rng = np.random.default_rng(0); IDX = np.stack([rng.integers(0, nc, nc) for _ in range(1000)])


def predict(var, k):
    Cvar = M.load(chfor(k), k)
    Cm = [CWsp] + ([Cvar[1], Cvar[2]] if var == "v1" else [SPb[1], SPb[2]]); Cd = [CW[k]] + Cm[1:]
    th = np.array([stored[var]["theta"][k][n] for n in TH_NAMES])
    A = M.fixed_point(split_terms(th, Cm, Cd)[2], Ttr_tot.sum(1), DJ, None, 3000)
    return split_pred(th, A, Cm, Cd)


def comps(lPd, lPm, T):
    """per-origin test log-likelihood and its decomposition log P(d,m|o) = log P(m|o) + log P(d|m,o)"""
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


# ---- nested rival SP*: best of {plain SP, penalised candidates} on the fit half (stage-1 criterion, single-mode destination model)
sel = {}
if city == "conc":
    tr0_, te0_, ch_, _ = pickle.load(open(os.path.join(gc, "e2_stage1.pkl"), "rb"))
    ll_sp = {"walk": -3.1646, "bike": ch_["bici"]["SP"]["ll_fit"], "car": ch_["auto"]["SP"]["ll_fit"]}; ll_pen = {"walk": -3.1604, "bike": ch_["bici"]["SPpen"]["ll_fit"], "car": ch_["auto"]["SPpen"]["ll_fit"]}
    src = "walk: barrido/log_refit_B.txt (cleaned strict fit half: SP -3.1646; best penalised = sp_logdeg 0.003906, -3.1604); bike/car: gran_concepcion/e2_stage1.pkl"
else:
    ch_ = json.load(open(os.path.join(BAR, f"res_refit_clean_{city}_{rule}.json")))["chosen"]
    ll_sp = {m: ch_[m]["SP"]["ll_fit"] for m in ("walk", "bike", "car")}; ll_pen = {m: ch_[m]["SPpen"]["ll_fit"] for m in ("walk", "bike", "car")}
    src = f"barrido/res_refit_clean_{city}_{rule}.json (stage-1 fit-half log-lik of the chosen SP and SPpen)"
for m in ("walk", "bike", "car"):
    sel[m] = {"ll_fit_plain_SP": ll_sp[m], "ll_fit_best_penalised": ll_pen[m], "margin": ll_pen[m] - ll_sp[m], "SP_star": "SPpen" if ll_pen[m] > ll_sp[m] else "SP"}
res = {"city": city, "rule": rule, "n_test_trips": ntest, "n_fit_trips": [int(x.sum()) for x in TR], "nested_rival_selection": {"source": src, **sel}, "reproduction": {}, "panels": {}, "tost": {}}
PRED = {}; COMP = {}
for var in ("v1", "v2"):
    if var not in stored: print("missing stored variant", var); continue
    COMP[var] = {}
    for k in ("SP", "SPpen", "PI"):
        lPd, lPm = predict(var, k); COMP[var][k] = comps(lPd, lPm, TE)
        mine = float(COMP[var][k]["joint"].sum() / sum(ntest)); st = stored[var]["ll_test"][k]["all"]
        res["reproduction"][f"{var}/{k}"] = {"recomputed_ll_test": mine, "stored_ll_test": st, "abs_diff": abs(mine - st)}
        print(city, var, k, f"recomputed {mine:.5f} stored {st:.5f}", flush=True)
    SPstar = {m: ("SPpen" if sel[m]["SP_star"] == "SPpen" else "SP") for m in sel}
    # SP* is SPpen in every city x mode here; if a mode ever selected SP the per-mode arrays would mix (handled below)
    assert all(v_ == "SPpen" for v_ in SPstar.values()), SPstar
    res["panels"][var] = {}; ca = COMP[var]
    for nm, (a, b) in {"PI - plain SP": ("PI", "SP"), "PI - SP* (nested rival)": ("PI", "SPpen"), "SP* - plain SP": ("SPpen", "SP")}.items():
        res["panels"][var][nm], dr = contrast(ca[a], ca[b])
        if nm == "PI - plain SP":
            st = stored[var]["PI_minus_SP"]["all"]["gain"]; res["reproduction"][f"{var}/PI-SP gain"] = {"recomputed": res["panels"][var][nm]["total"]["gain"], "stored": st}
            q = np.percentile(dr, [5, 95]); res["tost"][var] = {"gain": res["panels"][var][nm]["total"]["gain"], "CI90": [float(q[0]), float(q[1])], "smallest_equivalence_margin": float(max(abs(q[0]), abs(q[1]))),
                                                                  "equivalent_at_0.01": bool(q[0] > -0.01 and q[1] < 0.01), "CI95": res["panels"][var][nm]["total"]["CI95"]}
            if var == "v2": res["tost"]["v2_bootstrap_draws"] = [float(x) for x in dr]
# ---- R7 P0.3: conditional-on-walking destination equivalence, PI - plain SP: mean over held-out walking trips of log P_PI(d|m=walk,o) - log P_SP(d|m=walk,o)
out = {"city": city, "rule": rule, "n_walk_test_trips": ntest[0], "bootstrap": "origin zones, 1000 draws, seed 0"}
for var in COMP:
    g, bs = gain(COMP[var]["PI"]["dest_m"][0] - COMP[var]["SP"]["dest_m"][0], TE[0].sum(1)); r = {"mean": g["gain"]}
    for nm, q in (("90", (5, 95)), ("95", (2.5, 97.5))):
        ci = [float(x) for x in np.percentile(bs, q)]; r["CI" + nm] = ci; r["smallest_margin_" + nm] = float(max(abs(ci[0]), abs(ci[1]))); r["equivalent_at_0.01_" + nm] = bool(ci[0] > -0.01 and ci[1] < 0.01)
    out["panel_A" if var == "v1" else "panel_B"] = r
    print(city, var, r, flush=True)
json.dump(out, open(os.path.join(HERE, f"r7_walkdest_{city}.json"), "w"), indent=1)
