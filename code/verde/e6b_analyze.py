"""e6b_analyze.py - purpose-specific green weight in the walking destination model (EOD 2015). Protocol: E6_PROTOCOL.md.
Cross-fitted over spatial home blocks, nested block bootstrap. Bootstrap uses PI theta=2 (see amendment 1)."""
import json, os, sys, time
import numpy as np, pandas as pd
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "data_e6b")
LAMBDAS = (-1.0, -0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
CANDS = [("pi", 1.0), ("pi", 2.0), ("sp", 0)]
ALPHA, B = 0.5, int(os.environ.get("BOOT", "500"))
CS = {}


def loadC(fam, th, tag=""):
    return {l: np.where(np.isfinite(x := np.load(os.path.join(OUT, f"{tag}C_{fam}_{th}_{l}.npy")).astype(np.float64)), x, 1e3) for l in LAMBDAS}


def ipf(K, Oi, Dj, A, iters=150):
    for _ in range(iters):
      with np.errstate(all='ignore'):
        pred = A * (K.T @ (Oi / np.maximum(K @ A, 1e-300)))
        A = A * Dj / np.maximum(pred, 1e-300)
        if np.max(np.abs(pred - Dj) / np.maximum(Dj, 1e-9)) < 1e-4: break
    return A


def counts(nc, o, d, w):
    T = np.zeros((nc, nc)); np.add.at(T, (o, d), w); return T


def row(C, Ttr, Tte):
    """Same estimator as before, restricted to origin cells with trips in train or test (identical likelihood, faster); IPF tol 1e-3, 80 iterations."""
    act = np.where((Ttr.sum(1) + Tte.sum(1)) > 0)[0]
    Cs, Tr_, Te_ = C[act], Ttr[act], Tte[act]
    Oi = Tr_.sum(1); Dj = Ttr.sum(0) + ALPHA; cache = {}; ar = np.arange(len(act))
    def ev(b, A0):
        K = np.exp(-b * Cs); K[ar, act] = 0
        A = A0.copy()
        with np.errstate(all="ignore"):
            for _ in range(80):
                pred = A * (K.T @ (Oi / np.maximum(K @ A, 1e-300)))
                A = A * Dj / np.maximum(pred, 1e-300)
                if np.max(np.abs(pred - Dj) / np.maximum(Dj, 1e-9)) < 1e-3: break
            P = K * A[None]; P /= np.maximum(P.sum(1, keepdims=True), 1e-300)
            ll = float((Tr_ * np.log(np.maximum(P, 1e-300))).sum() / Tr_.sum())
        if not (np.isfinite(ll) and np.all(np.isfinite(A))): ll = -np.inf; A = Dj.copy(); P = np.zeros_like(P)
        cache[b] = (ll, A, P); return cache[b]
    grid = np.geomspace(0.02, 5.0, 10); A0 = Dj.copy()
    for b in grid:
        A0 = ev(b, A0)[1]
    bs = max(cache, key=lambda b: cache[b][0]); i = list(grid).index(bs)
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    for b in np.geomspace(lo, hi, 7)[1:-1]:
        ev(b, cache[bs][1])
    bs = max(cache, key=lambda b: cache[b][0]); ltr, A, P = cache[bs]
    with np.errstate(all="ignore"):
        lte = float((Te_ * np.log(np.maximum(P, 1e-300))).sum() / max(Te_.sum(), 1))
    return ltr, lte, float(Te_.sum()), float(bs)


def tables(Cdict, tr, te, nc):
    """per lambda: (train LL per trip, test LL per trip, n_test, beta). tr/te: arrays (o,d,w)."""
    Ttr, Tte = counts(nc, *tr), counts(nc, *te)
    return {l: row(Cdict[l], Ttr, Tte) for l in LAMBDAS}


def sel(tab):
    """lambda maximizing train LL; returns (lambda, test LL at lambda, test LL at 0, n_test)."""
    l = max(tab, key=lambda x: tab[x][0]); return l, tab[l][1], tab[0.0][1], tab[l][2]


# ---- tasks -----------------------------------------------------------------------------------
def _init(cands):
    setup()
    for fam, th in cands: CS[(fam, th)] = loadC(fam, th)


def point_task(args):
    grp_name, mask_name, fam, th, direction = args
    t = TRIPS; nc = NC
    m = GROUPS[grp_name] & KEEP[mask_name]
    trA = t[m & t.foldA.values]; trB = t[m & ~t.foldA.values]
    tr, te = (trA, trB) if direction == "A" else (trB, trA)
    f = lambda d: (d.o.values, d.d.values, np.ones(len(d)))
    return args, tables(CS[(fam, th)], f(tr), f(te), nc)


def boot_task(args):
    seed, = args
    rng = np.random.default_rng(seed); t = TRIPS; nc = NC; out = {}
    ub = {True: np.unique(t.block[t.foldA.values]), False: np.unique(t.block[~t.foldA.values])}
    bw = {}
    for fa in (True, False):
        pick = rng.choice(ub[fa], len(ub[fa])); u, c = np.unique(pick, return_counts=True); bw[fa] = dict(zip(u, c))
    w = np.array([bw[fa].get(b, 0) for fa, b in zip(t.foldA.values, t.block.values)], float)
    for g in ("leisure", "work"):
        for dr in ("A", "B"):
            trf = (t.foldA.values if dr == "A" else ~t.foldA.values); m = GROUPS[g]
            tr = (t.o.values[m & trf], t.d.values[m & trf], w[m & trf]); te = (t.o.values[m & ~trf], t.d.values[m & ~trf], w[m & ~trf])
            # train weights and test weights come from separate resamples of their own fold
            out[(g, dr)] = tables(CS[("pi", 2.0)], tr, te, nc)
    return out


def summarize_boot(res):
    lam = {g: np.array([np.mean([sel(r[(g, d)])[0] for d in "AB"]) for r in res]) for g in ("leisure", "work")}
    gain = {}
    for g in ("leisure", "work"):
        tot = 0; n = 0; tot0 = 0
        out = []
        for r in res:
            num = sum(sel(r[(g, d)])[1] * sel(r[(g, d)])[3] for d in "AB"); num0 = sum(sel(r[(g, d)])[2] * sel(r[(g, d)])[3] for d in "AB"); n = sum(sel(r[(g, d)])[3] for d in "AB")
            out.append((num - num0) / max(n, 1))
        gain[g] = np.array(out)
    ci = lambda x: [float(a) for a in np.percentile(x, [2.5, 97.5])]
    diff = lam["leisure"] - lam["work"]
    return {"lambda_leisure": {"mean": float(lam["leisure"].mean()), "CI95": ci(lam["leisure"])}, "lambda_work": {"mean": float(lam["work"].mean()), "CI95": ci(lam["work"])},
            "lambda_leisure_minus_work": {"mean": float(diff.mean()), "CI95": ci(diff), "share_boot_positive": float((diff > 0).mean())},
            "test_gain_over_lambda0_per_trip": {g: {"mean": float(gain[g].mean()), "CI95": ci(gain[g])} for g in gain}, "B": len(res)}


def setup():
    global TRIPS, NC, GROUPS, KEEP
    t = pd.read_parquet(os.path.join(OUT, "trips.parquet")); gc = np.load(os.path.join(OUT, "gcell.npy"))
    TRIPS, NC = t, len(gc)
    GROUPS = {"leisure": (t.grp == "leisure").values, "work": (t.grp == "work").values, "other": (t.grp == "other").values, "leisure13": t.leisure13.values}
    q = np.quantile(gc, 0.75)
    KEEP = {"all": np.ones(len(t), bool), "D1_no_green_dest": (gc[t.d.values] < q)}


if __name__ == "__main__":
    setup()
    t0 = time.time()
    with Pool(10, initializer=_init, initargs=(CANDS,)) as pool:
        specs = [(g, mk, fam, th, dr) for (g, mk) in [("leisure", "all"), ("work", "all"), ("other", "all"), ("leisure13", "all"), ("leisure", "D1_no_green_dest"), ("work", "D1_no_green_dest")]
                 for fam, th in CANDS for dr in "AB"]
        P = dict(pool.map(point_task, specs, chunksize=1)); print("point done", time.time() - t0, flush=True)
        R = {"n_trips": {k: int(v.sum()) for k, v in GROUPS.items()}}
        for (g, mk) in [("leisure", "all"), ("work", "all"), ("other", "all"), ("leisure13", "all"), ("leisure", "D1_no_green_dest"), ("work", "D1_no_green_dest")]:
            res = {"profile_test_LL": {}}
            tot = {}
            for dr in "AB":
                # choose (family, theta, lambda) on the training half
                best = max(CANDS, key=lambda c: max(v[0] for v in P[(g, mk, c[0], c[1], dr)].values()))
                l, ll, ll0, n = sel(P[(g, mk, best[0], best[1], dr)])
                # baseline lambda=0: best family at lambda=0 on train
                b0 = max(CANDS, key=lambda c: P[(g, mk, c[0], c[1], dr)][0.0][0]); ll0 = P[(g, mk, b0[0], b0[1], dr)][0.0][1]
                res[f"fit_on_{dr}"] = {"family": best, "lambda": l, "beta": P[(g, mk, best[0], best[1], dr)][l][3], "test_LL_trip": ll, "test_LL_lambda0": ll0, "n_test": n}
                tot[dr] = (ll * n, ll0 * n, n)
                res["profile_test_LL"][dr] = {f"{c[0]}{c[1]}": {str(lm): [round(x, 5) for x in P[(g, mk, c[0], c[1], dr)][lm][:2]] for lm in LAMBDAS} for c in CANDS}
            n = sum(v[2] for v in tot.values())
            res["crossfit_gain_over_lambda0_per_trip"] = (sum(v[0] for v in tot.values()) - sum(v[1] for v in tot.values())) / n
            res["lambda_hat_mean"] = float(np.mean([res[f"fit_on_{d}"]["lambda"] for d in "AB"]))
            R[f"{g}|{mk}"] = res
        # common vs separate lambda for leisure+work (PI theta 2), cross-fitted
        for dr in "AB": pass
        sep = com = base = 0.0; N = 0
        for dr in "AB":
            tl, tw = P[("leisure", "all", "pi", 2.0, dr)], P[("work", "all", "pi", 2.0, dr)]
            lc = max(LAMBDAS, key=lambda x: tl[x][0] * 1 + tw[x][0] * 1)
            ls, lw = sel(tl)[0], sel(tw)[0]
            nl, nw = tl[0.0][2], tw[0.0][2]
            sep += tl[ls][1] * nl + tw[lw][1] * nw; com += tl[lc][1] * nl + tw[lc][1] * nw; base += tl[0.0][1] * nl + tw[0.0][1] * nw; N += nl + nw
        R["separate_vs_common_lambda_PI2"] = {"separate_minus_common_per_trip": (sep - com) / N, "common_minus_zero_per_trip": (com - base) / N}
        json.dump(R, open(os.path.join(HERE, "res_e6b_point.json"), "w"), indent=1, default=float)
        print("bootstrapping", flush=True)
        res = pool.map(boot_task, [(5000 + s,) for s in range(B)], chunksize=2)
        R["bootstrap_PI2"] = summarize_boot(res)
        json.dump(R, open(os.path.join(HERE, "res_e6b.json"), "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in R.items() if k != "n_trips"} if False else {k: (v if k.startswith("boot") or k.startswith("sep") else {kk: vv for kk, vv in v.items() if kk != "profile_test_LL"}) for k, v in R.items() if k != "n_trips"}, indent=1, default=float))
