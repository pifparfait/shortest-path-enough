"""F1: regularised destination attractiveness A_d for the engine + learning curve. Stored LLM responses only (no API); run: python f1_attractiveness.py conc|tc
Methods (all: MNL, mu=1, theta=[asc_bike, asc_car, b_walk, b_bike, b_car] refit on the n fit trips):
  base : A_d fixed point with pseudo-count 0.5 (as published)
  a    : same, pseudo-count alpha chosen by 3-fold household CV *inside the n fit trips* on the model's full-choice log-lik, grid 0.5..512, theta fixed at the base-fit theta
  b    : log A_d = Z_d gamma (no free per-zone parameters), gamma and theta by ML on the n fit trips.
         Z: [log dist-to-centroid-of-all-cells, its square, log(1+arrivals of the subset)] (+ log ALAND for Twin Cities). Only fit-trip counts and geography are used.
Theta is fitted with 3 outer iterations (not 30) to keep the many refits tractable."""
import contextlib, io, json, os, sys, time
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
city = sys.argv[1]; HERE = os.path.dirname(os.path.abspath(__file__)); FEY = os.path.join(HERE, ".."); LC = os.path.join(FEY, "llm_costo"); OUT = os.path.join(LC, "out")
sys.path.insert(0, HERE)
import e3_fastfit as FF
OUTER = int(os.environ.get("OUTER", 3)); REPS = {30: 5, 100: 5, 300: 5, 1000: int(os.environ.get("R1000", 2)), "all": 1}; B = 5000; ALPHAS = [0.5, 2, 8, 32, 128, 512]
if city == "conc":
    os.chdir(os.path.join(FEY, "gran_concepcion")); sys.path.insert(0, LC); import llm_vs_feynman as T
    v, cells, cid, FM, arrivals, MODES = T.load_feynman(); NC = len(cells)
    trips500 = T.build_sets(v, cid, arrivals, 500); trips = T.build_sets(v, cid, arrivals, 10 ** 6)
    te = v[~v.ajuste].reset_index(drop=True); te = te.iloc[np.random.default_rng(0).permutation(len(te))[:10 ** 6]]; hh_all = te.hogar.values
    import h3; ll_ = np.array([h3.cell_to_latlng(c) for c in cells]); lat, lng = ll_[:, 0], ll_[:, 1]; extra = []
    fit = v[v.ajuste]; fo = np.array([cid[a] for a in fit.oc]); fd = np.array([cid[a] for a in fit.dc]); fm = np.array([MODES.index(m) for m in fit.modo]); fh = fit.hogar.values
    CACHE = "cache_claude-sonnet-5-5_fs30.jsonl"; others = ["cache_claude-haiku-4-5.jsonl", "cache_claude-haiku-4-5_fs30.jsonl", "cache_claude-sonnet-5-5.jsonl", "cache_jev_fs30.jsonl"]
else:
    sys.path.insert(0, LC); import llm_vs_feynman_tc as T
    import pandas as pd
    v, NC, FM, arrivals, SP = T.load_feynman(); trips500 = T.build_sets(v, arrivals, 200); trips = T.build_sets(v, arrivals, 10 ** 6); hh_all = np.array([t["hh"] for t in trips])
    import e8_data as D
    vv, _, _ = D.load("tc"); cellids = sorted(set(vv.oc) | set(vv.dc)); z = pd.read_parquet(os.path.join(D.TCD, "data", "zonas.parquet")).set_index("GEOID").loc[cellids]
    lat, lng = z.lat.values, z.lng.values; extra = [np.log(z.ALAND.values.astype(float) + 1.0)]
    fit = v[v.ajuste]; fo = fit.o.values.astype(int); fd = fit.d.values.astype(int); fm = fit.m.values.astype(int); fh = fit.hh.values
    CACHE = "cache_tc_claude-sonnet-5-5_fs30.jsonl"; others = []
assert all(a["o"] == b["o"] and a["dests"] == b["dests"] for a, b in zip(trips500, trips)), "prefix mismatch"
import run_eod_e2 as X, run_eod as E
KEYS = [f"D{j+1}|{m}" for j in range(T.K_DEST) for m in ("walk", "bike", "car")]
import re
def load(f):
    Dd = {}
    for ln in open(os.path.join(OUT, f)):
        r = json.loads(ln)
        if "text" in r or "probs" in r:
            try:
                d = r["probs"] if "probs" in r else json.loads(re.search(r"\{.*\}", r["text"], re.S).group(0)); p = np.array([float(d[k]) for k in KEYS])
                if np.isfinite(p).all() and p.sum() > 0 and (p >= 0).all(): Dd[r["i"]] = p
            except Exception: pass
    return Dd
S = load(CACHE); ids = set(S)
for f in others: ids &= set(load(f))
idx = np.array(sorted(ids)); tidx = lambda t: t["true_d"] * 3 + t["true_m"]
def sonnet_ll(i): p = np.maximum(S[i], 1e-4); p /= p.sum(); return float(np.log(p[tidx(trips[i])]))
sonnet = np.array([sonnet_ll(i) for i in idx]); g = hh_all[idx]
def cboot(x, g, B=B, seed=1):
    rng = np.random.default_rng(seed); u, inv = np.unique(g, return_inverse=True); k = len(u); sx = np.bincount(inv, weights=x, minlength=k); sn = np.bincount(inv, minlength=k).astype(float)
    ids_ = rng.integers(0, k, (B, k)); return sx[ids_].sum(1) / sn[ids_].sum(1)
def summ(x): m = cboot(np.asarray(x, float), g); return [float(np.mean(x)), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
def ll_trips(M, ii):
    out = np.empty(len(ii))
    for a, i in enumerate(ii):
        t = trips[i]; p = T.softmax(T.feynman_logits(M, t["o"], t["dests"]).ravel()); out[a] = np.log(p[tidx(t)])
    return out
# ---- geography covariates (no trips)
KX = 111.32 * np.cos(np.radians(lat.mean())); xy = np.column_stack([(lng - lng.mean()) * KX, (lat - lat.mean()) * 111.32]); dist = np.sqrt((xy ** 2).sum(1)) + 0.1
Zgeo = np.column_stack([np.log(dist), np.log(dist) ** 2] + extra); Zgeo = (Zgeo - Zgeo.mean(0)) / Zgeo.std(0)
def T3_of(sel):
    T3 = [np.zeros((NC, NC)) for _ in range(3)]
    for m in range(3): k = sel[fm[sel] == m]; np.add.at(T3[m], (fo[k], fd[k]), 1)
    return T3
def full_choice_ll(theta, logA, Cs, sel):
    """model's full-choice log-lik per trip (destination among all cells but own, + mode) for trips `sel`"""
    asc = (0.0, theta[0], theta[1]); beta = theta[2:5]; tot = 0.0
    for o in np.unique(fo[sel]):
        k = sel[fo[sel] == o]; V = [asc[j] - beta[j] * Cs[j][o] for j in range(3)]; Sx = logsumexp(np.stack(V), axis=0); L = logA + Sx; L[o] = -np.inf; lse = logsumexp(L)
        for t in k: tot += L[fd[t]] - lse + V[fm[t]][fd[t]] - Sx[fd[t]]
    return tot / len(sel)
INIT = None
def fit_base(Cs, T3, alpha): th, A, _ = FF.fit(Cs, T3, alpha, outer=OUTER, tol=1e-6, th0=INIT); return th, A
def fit_a(Cs, T3, sel, rng):
    th0, A0 = fit_base(Cs, T3, 0.5)
    hu = np.unique(fh[sel]); rng.shuffle(hu); folds = np.array_split(hu, 3); sc = {a: 0.0 for a in ALPHAS}; used = 0
    for f in folds:
        te_m = np.isin(fh[sel], f); trn, tst = sel[~te_m], sel[te_m]
        if len(trn) == 0 or len(tst) == 0: continue
        P = FF.prep_rows(Cs, T3_of(trn)); Sr = FF._V(th0, P)[1]; used += len(tst)
        for a in ALPHAS:
            A = FF.fixed_point(Sr, P, P["Dsum"] + a, iters=150); sc[a] += full_choice_ll(th0, np.log(A), Cs, tst) * len(tst)
    best = max(ALPHAS, key=lambda a: sc[a]); th, A = fit_base(Cs, T3, best) if best != 0.5 else (th0, A0)
    return th, A, best
def fit_b(Cs, T3, sel):
    cnt = np.zeros(NC); np.add.at(cnt, fd[sel], 1); Z = np.column_stack([Zgeo, (np.log1p(cnt) - np.log1p(cnt).mean()) / (np.log1p(cnt).std() + 1e-9)]); k = Z.shape[1]
    P = FF.prep_rows(Cs, T3); ntr = P["Otot"].sum(); x0 = np.r_[(np.array([-2.0, -1.0, 1.0, 1.0, 0.5]) if INIT is None else INIT), np.zeros(k)]
    f = lambda x: -FF.ll_at(x[:5], P, Z @ x[5:]) / ntr
    r = minimize(f, x0, method="L-BFGS-B", bounds=[(-30, 30)] * 2 + [(0, 10)] * 3 + [(-5, 5)] * k); return r.x[:5], np.exp(Z @ r.x[5:] - (Z @ r.x[5:]).mean()), r.x[5:]
def run_one(imp, sel, rng, method):
    global INIT
    INIT = np.array(FM[imp]["theta"][:5]) if os.environ.get("INIT_PUB") else None   # warm start only (optimum is not constrained)
    Cs = FM[imp]["Cs"]; T3 = T3_of(sel); extra_ = {}
    if method == "base": th, A = fit_base(Cs, T3, 0.5)
    elif method == "a": th, A, al = fit_a(Cs, T3, sel, rng); extra_["alpha"] = al
    else: th, A, gam = fit_b(Cs, T3, sel); extra_["gamma"] = gam.tolist()
    return dict(kind="mnl", Cs=Cs, theta=th, logA=np.log(A)), extra_
res = {"city": city, "n_identical": int(len(idx)), "n_households": int(len(np.unique(g))), "n_full_heldout_trips": len(trips), "n_fit_trips": int(len(fo)), "sonnet30_identical": summ(sonnet), "reps": {str(k): r for k, r in REPS.items()}, "rows": []}
NF = len(fo); allidx = np.arange(len(trips)); rng = np.random.default_rng(2025); t00 = time.time()
sizes = [30, 100, 300, 1000, "all"]; imps = os.environ.get("IMPS", "PI,SPpen,SP").split(",")
for imp in imps:
    for n in sizes:
        for method in ("base", "a", "b"):
            per, perfull, extras = [], [], []
            for r in range(REPS[n]):
                sel = np.arange(NF) if n == "all" else rng.choice(NF, n, replace=False)
                t0 = time.time(); M, ex = run_one(imp, sel, rng, method); per.append(ll_trips(M, idx)); perfull.append(ll_trips(M, allidx).mean()); extras.append(ex)
                print(f"[{time.time()-t00:6.0f}s] {imp} n={n} {method} rep {r}: identical LL {per[-1].mean():.3f}  held-out half {perfull[-1]:.3f}  {ex.get('alpha','')} ({time.time()-t0:.0f}s)", flush=True)
            e = np.mean(per, 0); row = dict(imp=imp, n=n, method=method, reps=len(per), identical_ll=summ(e), diff_vs_sonnet=summ(e - sonnet), rep_sd_identical=float(np.std([p.mean() for p in per])) if len(per) > 1 else None,
                                            full_heldout_ll_mean=float(np.mean(perfull)), rep_sd_full=float(np.std(perfull)) if len(per) > 1 else None, alpha_chosen=[x.get("alpha") for x in extras] if method == "a" else None)
            res["rows"].append(row); json.dump(res, open(os.path.join(HERE, f"f1_{city}.json"), "w"), indent=1)
