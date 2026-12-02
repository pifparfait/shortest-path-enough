"""E3: LLM (Sonnet 5.5, 30-shot) vs engine on identical trips, from STORED responses only (no API, no keys read), + engine learning curve (engine refit only).
   python e3_noninferiority.py conc|tc   (run from any cwd; it chdirs into gran_concepcion for the Concepcion loader)
engine = Feynman PI (MNL mu=1, common A_d), also reported: SPpen, SP.  Per-trip score = log prob of the true option among 30 (uniform = -3.401)."""
import io, contextlib, json, os, re, sys, time
import numpy as np
city = sys.argv[1]; HERE = os.path.dirname(os.path.abspath(__file__)); FEY = os.path.join(HERE, ".."); LC = os.path.join(FEY, "llm_costo"); OUT = os.path.join(LC, "out")
B = 10000; FLOOR = 1e-4
if city == "conc":
    os.chdir(os.path.join(FEY, "gran_concepcion")); sys.path.insert(0, LC); import llm_vs_feynman as T
    v, cells, cid, FM, arrivals, MODES = T.load_feynman(); trips = T.build_sets(v, cid, arrivals, 500); NAME = "Sonnet 5.5 30-shot"; CACHE = "cache_claude-sonnet-5-5_fs30.jsonl"
    # household of each trip: same permutation as build_sets
    te = v[~v.ajuste].reset_index(drop=True); te = te.iloc[np.random.default_rng(0).permutation(len(te))[:500]]
    hh = te.hogar.values; assert all(cid[a] == t["o"] and cid[b] == t["dests"][t["true_d"]] for a, b, t in zip(te.oc, te.dc, trips)), "trip/household misalignment"
    # identical set = trips with parsed answers in every stored method (as in LLM_IDENTICAL_TRIPS.md)
    others = ["cache_claude-haiku-4-5.jsonl", "cache_claude-haiku-4-5_fs30.jsonl", "cache_claude-sonnet-5-5.jsonl", "cache_jev_fs30.jsonl"]
else:
    sys.path.insert(0, LC); import llm_vs_feynman_tc as T
    v, nc, FM, arrivals, SP = T.load_feynman(); trips = T.build_sets(v, arrivals, 300); NAME = "Sonnet 5.5 30-shot"; CACHE = "cache_tc_claude-sonnet-5-5_fs30.jsonl"
    hh = np.array([t["hh"] for t in trips]); others = []
KEYS = [f"D{j+1}|{m}" for j in range(T.K_DEST) for m in ("walk", "bike", "car")]
def raw_probs(r):
    try:
        d = r["probs"] if "probs" in r else json.loads(re.search(r"\{.*\}", r["text"], re.S).group(0)); p = np.array([float(d[k]) for k in KEYS])
    except Exception: return None
    return p if (np.isfinite(p).all() and p.sum() > 0 and (p >= 0).all()) else None
def load(f):
    D = {}
    for ln in open(os.path.join(OUT, f)):
        r = json.loads(ln)
        if "text" in r or "probs" in r:
            p = raw_probs(r)
            if p is not None: D[r["i"]] = p
    return D
S = load(CACHE)
import os as _o
if city == "conc": S.update({i: p for i, p in load("cache_claude-sonnet-5-5_fs30_ext_anthropic.jsonl").items() if i not in S})   # trips 200-299 via Anthropic batch
idx_ident = set(S)   # EXT: all trips with a parsed Sonnet-30 answer (no other method required)
idx = sorted(idx_ident); n = len(idx); print("identical trips:", n, "sonnet parsed:", len(S))
tidx = lambda t: t["true_d"] * 3 + t["true_m"]
def llm_ll(i, floor=FLOOR):
    p = np.maximum(S[i], floor); p = p / p.sum(); return float(np.log(p[tidx(trips[i])]))
def eng_ll(M, i):
    t = trips[i]; p = T.softmax(T.feynman_logits(M, t["o"], t["dests"]).ravel()); return float(np.log(p[tidx(t)]))
def cboot(x, g, B=B, seed=1):
    """household-clustered bootstrap of the mean of x: resample households with replacement"""
    rng = np.random.default_rng(seed); u, inv = np.unique(g, return_inverse=True); k = len(u)
    sx = np.bincount(inv, weights=x, minlength=k); sn = np.bincount(inv, minlength=k).astype(float)
    ids = rng.integers(0, k, (B, k)); m = sx[ids].sum(1) / sn[ids].sum(1)
    return m
def summ(x, g):
    m = cboot(x, g); return dict(mean=float(np.mean(x)), ci95=[float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))], one_sided_lower_95=float(np.percentile(m, 5)), boot_se=float(m.std()))
g = hh[idx]; res = {"city": city, "n_trips": n, "n_households": int(len(np.unique(g))), "floor": FLOOR, "bootstrap": f"household-clustered, B={B}"}
sonnet = np.array([llm_ll(i) for i in idx]); res["sonnet30"] = summ(sonnet, g)
res["sonnet30_floor1e-3"] = summ(np.array([llm_ll(i, 1e-3) for i in idx]), g)
res["vs_sonnet"] = {}
for imp in ("PI", "SPpen", "SP"):
    e = np.array([eng_ll(FM[imp], i) for i in idx]); d = e - sonnet
    ni = {}
    for mg in (0.10, 0.20, 0.30):
        s = summ(d, g); ni[str(mg)] = dict(margin=mg, lower_95_ci=s["ci95"][0], lower_one_sided_95=s["one_sided_lower_95"], non_inferior_two_sided_ci_rule=bool(s["ci95"][0] > -mg), non_inferior_one_sided_95=bool(s["one_sided_lower_95"] > -mg),
                                          p_value_H0_diff_le_minus_margin=float(np.mean(cboot(d + mg, g) <= 0)) if False else float(np.mean(cboot(d, g) <= -mg)))
    res["vs_sonnet"][imp] = dict(engine=summ(e, g), engine_minus_sonnet=summ(d, g), sonnet_minus_engine=summ(-d, g), noninferiority=ni,
                                 share_trips_sonnet_better=float((sonnet > e).mean()))
json.dump(res, open(os.path.join(HERE, f"e3ext_{city}.json"), "w"), indent=1); print("NI part saved", flush=True); sys.exit()
# ---------------- learning curve: refit the engine (PI, MNL mu=1, common A_d) on n fit trips, score identical test trips
import run_eod_e2 as X, run_eod as E
fit_trips = None
if city == "conc":
    Ttr_full = None
    cidx = cid; fit = v[v.ajuste]; fo = np.array([cidx[a] for a in fit.oc]); fd = np.array([cidx[a] for a in fit.dc]); fm = np.array([MODES.index(m) for m in fit.modo]); Cs = FM["PI"]["Cs"]; ncell = len(cells)
else:
    fit = v[v.ajuste]; fo = fit.o.values.astype(int); fd = fit.d.values.astype(int); fm = fit.m.values.astype(int); Cs = FM["PI"]["Cs"]; ncell = nc
NF = len(fo); res["learning_curve"] = {"n_fit_trips_available": int(NF), "engine": "PI (impedance matrices fixed at the published selection); refit asc, beta, A_d on the subset", "points": []}
import e3_fastfit as FF
def refit(sel):
    T3 = [np.zeros((ncell, ncell)) for _ in range(3)]
    for m in range(3):
        k = sel[fm[sel] == m]; np.add.at(T3[m], (fo[k], fd[k]), 1)
    th, A, llf = FF.fit(Cs, T3, E.ALPHA)
    thf = FF.fit_theta_fixedA(Cs, T3, FM["PI"]["logA"])
    return dict(kind="mnl", Cs=Cs, theta=th, logA=np.log(A)), {"theta": list(th), "ll_fit": llf}, dict(kind="mnl", Cs=Cs, theta=thf, logA=FM["PI"]["logA"])
if os.environ.get("VALIDATE"):   # row-restricted objective == full objective at the published theta, on all fit trips
    T3 = [np.zeros((ncell, ncell)) for _ in range(3)]
    for m in range(3): k = np.where(fm == m)[0]; np.add.at(T3[m], (fo[k], fd[k]), 1)
    th0 = FM["PI"]["theta"]; Dj = sum(T3).sum(0) + E.ALPHA; ll_full, A = X.conc_ll(np.r_[th0, 1.0], Cs, T3, Dj, 1.0)
    P = FF.prep_rows(Cs, T3); A2 = FF.fixed_point(FF._V(th0, P)[1], P, Dj); print("VALIDATE full ll", ll_full, "row-restricted ll", FF.ll_at(th0, P, np.log(A2)), "max|logA diff|", np.abs(np.log(A) - np.log(A2)).max(), flush=True); sys.exit()
sizes = [30, 100, 300, 1000, NF]; reps = {30: 3, 100: 3, 300: 2, 1000: 1, NF: 1}
rng = np.random.default_rng(123)
for ns in sizes:
    per = []; per2 = []; ths = []
    for r in range(reps[ns]):
        sel = np.arange(NF) if ns == NF else rng.choice(NF, ns, replace=False)
        t0 = time.time()
        if ns == NF: M = FM["PI"]; out = {"theta": list(M["theta"])}; M2 = FM["PI"]   # all fit trips: the published fit (same data, same code)
        else: M, out, M2 = refit(sel)
        per.append(np.array([eng_ll(M, i) for i in idx])); per2.append(np.array([eng_ll(M2, i) for i in idx])); ths.append(out["theta"][:5])
        print(f"n_fit={ns} rep {r}: test LL {per[-1].mean():.4f} ({time.time()-t0:.0f}s)", flush=True)
    e = np.mean(per, 0); d = e - sonnet; e2 = np.mean(per2, 0); d2 = e2 - sonnet
    json.dump(res, open(os.path.join(HERE, f"e3_{city}.json"), "w"), indent=1)
    res["learning_curve"]["points"].append(dict(n_fit=int(ns), reps=reps[ns], engine_test_ll=summ(e, g), engine_minus_sonnet=summ(d, g), variant_A_fixed_from_full_fit_half=dict(engine_test_ll=summ(e2, g), engine_minus_sonnet=summ(d2, g), rep_sd_of_mean_ll=float(np.std([p.mean() for p in per2])) if len(per2) > 1 else None, noninferior={str(mg): bool(summ(d2, g)["ci95"][0] > -mg) for mg in (0.10, 0.20, 0.30)}), rep_sd_of_mean_ll=float(np.std([p.mean() for p in per])) if len(per) > 1 else None,
                                              mean_theta_asc_b_asc_c_bw_bb_bc=np.mean(ths, 0).tolist(),
                                              noninferior={str(mg): bool(summ(d, g)["ci95"][0] > -mg) for mg in (0.10, 0.20, 0.30)}))
json.dump(res, open(os.path.join(HERE, f"e3_{city}.json"), "w"), indent=1)
print(json.dumps({k: res[k] for k in ("n_trips", "n_households", "sonnet30")}, indent=1)); print(json.dumps(res["vs_sonnet"]["PI"], indent=1))
for p in res["learning_curve"]["points"]: print("A_d refit", p["n_fit"], round(p["engine_test_ll"]["mean"], 3), [round(x, 3) for x in p["engine_minus_sonnet"]["ci95"]], p["noninferior"])
