"""r6_fopt_bc.py (bike and car F_opt, Concepcion panel A; derived from r6_fopt.py).

Original docstring of r6_fopt.py:
r6_fopt.py <conc|tc|seattle>   R6 step 5 (walking only): the exact optimal-route comparator F_opt (Proposition 2) as a further walking rival in the cleaned (strict rule) joint model.
F_opt(o,d) = c*(o,d) - log p*(o,d) / theta on the walking network at the same theta as the path integral's walking theta (Concepcion 256, Twin Cities 2, Seattle 1), with P_ref = 1/outdeg and p* the total
reference probability of all shortest paths (exact DP on the shortest-path DAG, tie tolerance 1e-9 relative; see fopt.py and test_fopt.py).
Stage 2 is refit for the F_opt variants (warm start at the stored PI parameters); SP/SPpen/PI are rebuilt from the stored parameters as in r6_decomp.py.
Specifications: panel B (v2: bike and car plain SP, only the walking destination impedance varies): PI - F_opt and F_opt - plain SP;
panel A (v1: walking mode term plain SP; the F_opt variant keeps the PI bike and car impedances so that PI - F_opt isolates the walking destination impedance): PI - F_opt.
Totals and by mode, decomposed into mode and destination parts, origin-zone bootstrap (1,000 draws, seed 0)."""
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



sys.path.insert(0, HERE)
from fopt import fopt_matrix
assert city == "conc"
SHP = os.path.expanduser(os.environ.get("EOD_ROOT", "~/eod_data") + "/data/osm/raw/chile-250101-free-shp/gis_osm_roads_free_1.shp")
THB = {"bici": 32.0, "auto": 1.0}            # same theta as the PI of each mode (stage 1)
Fm, STAT = {}, {}
for mi, mode in ((1, "bici"), (2, "auto")):
    th = THB[mode]; G, nodes = M.build_graph(mode, cells, SHP)
    FP = os.path.join(R6M, f"fopt_{mode}_theta{th}.npz")
    if os.path.exists(FP): z = np.load(FP); F_, Cs_, LP_ = z["F"], z["Cs"], z["LP"]
    else:
        t0 = time.time(); F_, Cs_, LP_ = fopt_matrix(G.r, G.c, G.L, G.n, nodes, th, return_parts=True, progress=200); np.savez(FP, F=F_, Cs=Cs_, LP=LP_); print(mode, "F_opt computed", f"{time.time()-t0:.0f}s", flush=True)
    Csp_m = np.load(os.path.join(DATA, f"e2_{mode}_sp_None.npy")).astype(float); PIm = np.load(chosen0[mode]["PI"]["path"]).astype(float)
    fin = np.isfinite(F_) & np.isfinite(Csp_m) & np.isfinite(PIm); offd = ~np.eye(nc, dtype=bool); m_ = fin & offd
    nlp = -LP_ / th
    # test-trip weighted means
    Tt = TE[mi]; Wt = Tt * m_
    STAT[mode] = {"theta": th, "check_Cstar_equals_stored_SP_maxabs": float(np.nanmax(np.abs(Cs_[m_] - Csp_m[m_]))),
                  "mean_minus_logp_over_theta_km_all_pairs": float(np.mean(nlp[m_])), "mean_minus_logp_over_theta_km_test_trips": float((Wt * np.where(m_, nlp, 0)).sum() / Wt.sum()),
                  "mean_minus_logp_all_pairs": float(np.mean(-LP_[m_])), "mean_Fopt_minus_PI_km": float(np.mean(F_[m_] - PIm[m_])), "mean_PI_minus_SP_km": float(np.mean(PIm[m_] - Csp_m[m_])),
                  "mean_Fopt_minus_SP_km": float(np.mean(F_[m_] - Csp_m[m_])), "corr_Fopt_PI": float(np.corrcoef(F_[m_], PIm[m_])[0, 1]), "mean_SP_km": float(np.mean(Csp_m[m_]))}
    print(mode, STAT[mode], flush=True)
    Fm[mode] = np.where(np.isfinite(F_), F_, 1e3)
CvarPI = M.load(chfor("PI"), "PI")
var = "v1"; th0 = [stored[var]["theta"]["PI"][n] for n in TH_NAMES]
res = {"city": city, "rule": "strict (cleaned)", "spec": "panel A (v1): walking mode term plain SP", "n_test_trips": ntest, "stats": STAT, "theta": {}, "ll_test": {}, "panels": {}}
COMP = {}
for k in ("SP", "PI"):
    lPd, lPm = predict(var, k); COMP[k] = comps(lPd, lPm, TE)
def run(label, Cwd, Cb, Cc):
    Cm = [CWsp, Cb, Cc]; Cd = [Cwd, Cb, Cc]
    th, A, llf = fit_split(Cm, Cd, TR, label, th0); lPd, lPm = split_pred(th, A, Cm, Cd); COMP[label] = comps(lPd, lPm, TE); res["theta"][label] = dict(zip(TH_NAMES, [float(x) for x in th]))
SPb = M.load(chfor("SP"), "SP")
run("FOPT_wPI", CW["PI"], Fm["bici"], Fm["auto"])             # walking destination impedance = PI (as in panel A), bike/car = F_opt
run("PIbc_wSP", CWsp, CvarPI[1], CvarPI[2])                    # walking plain, bike/car = PI (isolates bike/car)
run("FOPT_wSP", CWsp, Fm["bici"], Fm["auto"])                  # walking plain, bike/car = F_opt
for k in COMP: res["ll_test"][k] = float(COMP[k]["joint"].sum() / sum(ntest))
print(res["ll_test"], flush=True)
for nm, (a_, b_) in {"PI - F_opt (walking PI)": ("PI", "FOPT_wPI"), "F_opt - plain SP (walking PI)": ("FOPT_wPI", "SP"), "PI - plain SP (panel A)": ("PI", "SP"),
                     "PI_bc - F_opt_bc (walking plain)": ("PIbc_wSP", "FOPT_wSP"), "F_opt_bc - plain SP (walking plain)": ("FOPT_wSP", "SP"), "PI_bc - plain SP (walking plain)": ("PIbc_wSP", "SP")}.items():
    res["panels"][nm], _ = contrast(COMP[a_], COMP[b_])
json.dump(res, open(os.path.join(HERE, "r6_fopt_bc_conc.json"), "w"), indent=1, default=float)
print("done")
