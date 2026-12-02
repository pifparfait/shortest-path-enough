"""
robustness.py — Three checks of the Bluebikes (OSM) result after the review (M1, M2):

  1. STABLE F: path integral with the potential-shifted log Z (no clamp at 1e-300), θ grid extended
     to 256, training profile, and share of station pairs / test trips the old clamp would have cut.
  2. SHORTEST PATH WITH A CROSSING (INTERSECTION) PENALTY, the zero-temperature rival of the
     reference walk: Dijkstra on  c + λ·log deg⁺(u)  (λ free)  and on  c + μ  (constant cost per
     intersection crossed, μ free), untyped and with road-type multipliers.
  3. DEGREE-2 CHAINS MERGED: every non-station node with exactly two neighbours is contracted
     (edge lengths are added per road type), so P_ref = 1/deg no longer depends on how OSM splits a way.

All models share the destination model of run_osm.py (A_d, β fitted in the fit month; evaluated in the
test month) and the same multiplier grid, θ/λ/μ/β chosen on the FIT month only.

    python robustness.py data/osm.osm.gz 202607 202608 "July 2026 -> August 2026" res_robust_2026.json
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

import bluebikes_model as bm
import run_osm as R
from osm_network import load_osm
from rsp_stable import log_zh_stable

THETAS = (2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0)
LAMBDAS = (0.0,) + tuple(round(1.0 / t, 6) for t in (256.0, 128.0, 64.0, 32.0, 16.0, 8.0))   # km per log-degree
MUS = (0.005, 0.01, 0.02, 0.03, 0.05)                                                        # km per intersection
CTX: dict = {}


# ---------------------------------------------------------------------------
# Networks
# ---------------------------------------------------------------------------
def with_kinds(H):
    """(r, c, Lk[E, K], kinds): per-edge length split by road type, so merged edges keep their composition."""
    kinds = list(np.unique(H.kind))
    Lk = np.zeros((len(H.r), len(kinds)))
    Lk[np.arange(len(H.r)), [kinds.index(k) for k in H.kind]] = H.L
    return H.r.copy(), H.c.copy(), Lk, kinds


def contract_degree2(r, c, Lk, keep, n):
    """Merges non-`keep` nodes whose in- and out-neighbour sets are the same two nodes (a chain link).
    Parallel edges produced by the merge keep the shorter one (same rule as osm_network.load_osm)."""
    out = [dict() for _ in range(n)]; inn = [dict() for _ in range(n)]
    for e in range(len(r)):
        out[r[e]][c[e]] = Lk[e]; inn[c[e]][r[e]] = Lk[e]
    keep = set(int(k) for k in keep); alive = np.ones(n, bool)
    changed = True
    while changed:
        changed = False
        for x in range(n):
            if not alive[x] or x in keep or len(out[x]) != 2 or set(out[x]) != set(inn[x]):
                continue
            a, b = list(out[x])
            new = {(a, b): out[a][x] + out[x][b], (b, a): out[b][x] + out[x][a]}
            for y in (a, b):
                del out[y][x]; del inn[y][x]
            for (u, v), vec in new.items():
                if v not in out[u] or vec.sum() < out[u][v].sum():
                    out[u][v] = vec; inn[v][u] = vec
            out[x] = {}; inn[x] = {}; alive[x] = False; changed = True
    idx = -np.ones(n, dtype=int); idx[alive] = np.arange(alive.sum())
    R, C, V = [], [], []
    for u in np.where(alive)[0]:
        for v, vec in out[u].items():
            R.append(idx[u]); C.append(idx[v]); V.append(vec)
    return np.array(R), np.array(C), np.array(V), idx, int(alive.sum())


def edge_cost(net, k):
    N = CTX["nets"][net]
    if k is None:
        return N["Lk"].sum(1)
    m = CTX["mults"][k]
    return N["Lk"] @ np.array([m.get(x, 1.0) for x in N["kinds"]])


# ---------------------------------------------------------------------------
# Tasks (run in worker processes)
# ---------------------------------------------------------------------------
def dist_sp_cost(N, cost, extra=None):
    r, c, n, nodes = N["r"], N["c"], N["n"], N["nodes"]
    w = cost if extra is None else cost + extra
    # dedupe (r, c) keeping the cheapest, since a csr matrix would sum duplicates
    o = np.lexsort((w, c, r)); rr, cc, ww = r[o], c[o], w[o]
    f = np.ones(len(rr), bool); f[1:] = (rr[1:] != rr[:-1]) | (cc[1:] != cc[:-1])
    return R.dist_sp((rr[f], cc[f], ww[f]), nodes, n)


def evaluate(Cc):
    """Best β on the fit month; per-origin log-likelihood on the test month."""
    Ttr, Tte, side = CTX["Ttr"], CTX["Tte"], CTX["side"]
    Cc = np.where(np.isfinite(Cc), Cc, 1e3)
    best = None
    for b in R.BETAS:
        A = bm.fit_dest(Cc, Ttr, b); ll, _ = bm.loglik_dest(Cc, A, b, Ttr)
        if best is None or ll > best[0]:
            best = (ll, b, A)
    ll_tr, b, A = best
    lo, P = R.per_origin(Cc, A, b, Tte)
    ce, obs_c, pred_c = bm.cross_share_error(P, Tte, side)
    return {"ll_fit": float(ll_tr), "beta": float(b), "lo": lo, "ll_test": float(lo.sum() / Tte.sum()),
            "cross_obs": obs_c, "cross_pred": pred_c, "cross_err": ce}


def task(spec):
    kind, net, k, p = spec
    N = CTX["nets"][net]
    cost = edge_cost(net, k)
    stats = {}
    if kind == "pi":
        a, unf, nb = log_zh_stable(N["r"], N["c"], cost, N["n"], N["nodes"], p, return_stats=True)
        w = CTX["Tte"]
        stats = {"pairs_clamped_old": float(unf.mean()), "trips_clamped_old": float((unf * w).sum() / w.sum())}
        res = evaluate(-a / p)
    elif kind == "sp":
        res = evaluate(dist_sp_cost(N, cost))
    elif kind == "sp_logdeg":
        deg = np.bincount(N["r"], minlength=N["n"])
        res = evaluate(dist_sp_cost(N, cost, p * np.log(deg[N["r"]])))
    elif kind == "sp_step":
        res = evaluate(dist_sp_cost(N, cost, np.full(len(cost), p)))
    elif kind == "pi_el":                       # untyped F and expected length, for the travel-time test
        a = log_zh_stable(N["r"], N["c"], cost, N["n"], N["nodes"], p)
        b = log_zh_stable(N["r"], N["c"], cost, N["n"], N["nodes"], p + 1e-3)
        return spec, {"F": -a / p, "EL": -(b - a) / 1e-3}
    elif kind == "sp_mat":
        return spec, {"D": dist_sp_cost(N, cost)}
    res.update(stats)
    return spec, res


# ---------------------------------------------------------------------------
def best_of(results, pred):
    """Best configuration (by FIT likelihood) among tasks whose spec satisfies pred."""
    c = [(s, r) for s, r in results.items() if pred(s)]
    return max(c, key=lambda t: t[1]["ll_fit"])


def run(G0, train, test, label, B=1000, seed=0, procs=14):
    t0 = time.time()
    tr, te = bm.load_trips(train), bm.load_trips(test)
    st = bm.stations(tr, te)
    st = st.loc[sorted(set(tr.start_station_id) & set(te.start_station_id))]
    H, nodes, _ = R.attach_stations(G0, st)
    sid = {s: k for k, s in enumerate(st.index)}; ns = len(st)
    Ttr, Tte = bm.od_counts(tr, sid, ns), bm.od_counts(te, sid, ns)
    r, c, Lk, kinds = with_kinds(H)
    r2, c2, Lk2, idx, n2 = contract_degree2(r, c, Lk, nodes, H.n)
    nets = {"base": dict(r=r, c=c, Lk=Lk, kinds=kinds, n=H.n, nodes=nodes),
            "contracted": dict(r=r2, c=c2, Lk=Lk2, kinds=kinds, n=n2, nodes=idx[nodes])}
    print(f"  [{label}] nodes {H.n} -> {n2} after merging degree-2 chains; directed edges {len(r)} -> {len(r2)}")
    CTX.update(nets=nets, mults=R.MULTS, Ttr=Ttr, Tte=Tte, side=st.side.values)
    ctx = mp.get_context("fork")

    specs = []
    for net in nets:
        for k in [None] + list(range(len(R.MULTS))):
            specs.append(("sp", net, k, None))
            for th in THETAS:
                specs.append(("pi", net, k, th))
    for k in [None] + list(range(len(R.MULTS))):                       # penalised SP rivals: base network
        for lam in LAMBDAS[1:]:
            specs.append(("sp_logdeg", "base", k, lam))
        for mu in MUS:
            specs.append(("sp_step", "base", k, mu))
    for net in nets:                                                    # matrices for the travel-time test
        specs.append(("sp_mat", net, None, None))
        for th in THETAS:
            specs.append(("pi_el", net, None, th))
    specs = sorted(specs, key=lambda s: -(s[0] == "pi" and s[3] >= 64))   # slowest first
    print(f"  [{label}] {len(specs)} tasks on {procs} processes")
    results = {}
    with ctx.Pool(procs) as pool:
        for i, (s, res) in enumerate(pool.imap_unordered(task, specs, chunksize=1)):
            results[s] = res
            if (i + 1) % 200 == 0:
                print(f"  [{label}] {i+1}/{len(specs)} ({time.time()-t0:.0f} s)")
    # the SP with lambda=0 / mu=0 is plain SP
    for net in nets:
        for k in [None] + list(range(len(R.MULTS))):
            results[("sp_logdeg", net, k, 0.0)] = results[("sp", net, k, None)]
            results[("sp_step", net, k, 0.0)] = results[("sp", net, k, None)]

    models = {}
    def pick(name, kind, net, typed, extra=None):
        key, res = best_of(results, lambda s, kind=kind, net=net, typed=typed:
                           s[0] == kind and s[1] == net and ((s[2] is not None) == typed))
        models[name] = {"spec": key, **res}
    for typed in (False, True):
        tt = " + road type" if typed else ""
        pick("SP" + tt, "sp", "base", typed)
        pick("SP + log-degree penalty" + tt, "sp_logdeg", "base", typed)
        pick("SP + per-intersection cost" + tt, "sp_step", "base", typed)
        pick("PI (stable F)" + tt, "pi", "base", typed)
        pick("SP, chains merged" + tt, "sp", "contracted", typed)
        pick("PI (stable F), chains merged" + tt, "pi", "contracted", typed)

    w = Tte.sum(1); rng = np.random.default_rng(seed)
    idxs = [rng.integers(0, ns, ns) for _ in range(B)]
    comps = []
    for tt in ("", " + road type"):
        comps += [("PI (stable F)" + tt, "SP" + tt),
                  ("PI (stable F)" + tt, "SP + log-degree penalty" + tt),
                  ("PI (stable F)" + tt, "SP + per-intersection cost" + tt),
                  ("PI (stable F), chains merged" + tt, "SP, chains merged" + tt),
                  ("PI (stable F), chains merged" + tt, "SP + log-degree penalty" + tt)]
    boot = {}
    for a, b_ in comps:
        d = models[a]["lo"] - models[b_]["lo"]
        bs = [d[i].sum() / w[i].sum() for i in idxs]
        boot[f"{a} - {b_}"] = {"gain_LL_per_trip": float(d.sum() / w.sum()),
                               "CI95": [float(x) for x in np.percentile(bs, [2.5, 97.5])]}

    # training profile of the stable PI, and share of pairs / trips the old clamp would have cut
    profile = {}
    for net in nets:
        for typed in (False, True):
            key = f"{net}{' typed' if typed else ''}"
            profile[key] = {}
            for th in THETAS:
                cs = [(s, rr) for s, rr in results.items() if s[0] == "pi" and s[1] == net and s[3] == th
                      and ((s[2] is not None) == typed)]
                s, rr = max(cs, key=lambda t: t[1]["ll_fit"])
                profile[key][th] = {"ll_fit": rr["ll_fit"], "ll_test": rr["ll_test"], "beta": rr["beta"],
                                    "mult": R.MULTS[s[2]] if s[2] is not None else None,
                                    "pairs_clamped_old": rr["pairs_clamped_old"], "trips_clamped_old": rr["trips_clamped_old"]}
    sp_ref = {net: {"untyped": best_of(results, lambda s, net=net: s[0] == "sp" and s[1] == net and s[2] is None)[1]["ll_fit"],
                    "typed": best_of(results, lambda s, net=net: s[0] == "sp" and s[1] == net and s[2] is not None)[1]["ll_fit"]}
              for net in nets}

    # travel times (test A): PI with expected length vs SP, base and merged
    a_tr, a_te = bm.od_durations(tr, sid), bm.od_durations(te, sid)
    side = st.side.values; times = {}
    for net in nets:
        cands = {"SP": {None: results[("sp_mat", net, None, None)]["D"]},
                 "PI expected length": {th: results[("pi_el", net, None, th)]["EL"] for th in THETAS}}
        for name, opts in cands.items():
            best = None
            for th, D in opts.items():
                x = D[a_tr.o, a_tr.d]; ok = np.isfinite(x)
                bb = bm.fit_line(x[ok], a_tr["median"].values[ok], a_tr["size"].values[ok])
                rr = bm.eval_line(bb, x[ok], a_tr["median"].values[ok], a_tr["size"].values[ok])
                if best is None or rr["R2"] > best[0]["R2"]:
                    best = (rr, th, bb, D)
            _, th, bb, D = best
            x = D[a_te.o, a_te.d]; cross = side[a_te.o] != side[a_te.d]
            y, ww = a_te["median"].values, a_te["size"].values
            times[f"{net}: {name}"] = {"theta": th, "all": bm.eval_line(bb, x, y, ww),
                                       "cross_river": bm.eval_line(bb, x[cross], y[cross], ww[cross]),
                                       "same_bank": bm.eval_line(bb, x[~cross], y[~cross], ww[~cross])}

    out = {"label": label, "stations": ns, "trips": {"fit": int(Ttr.sum()), "test": int(Tte.sum())},
           "network": {"nodes": int(H.n), "nodes_merged": n2, "edges": int(len(r)), "edges_merged": int(len(r2))},
           "models": {k: {kk: vv for kk, vv in v.items() if kk != "lo"} for k, v in models.items()},
           "bootstrap": boot, "pi_profile": profile, "sp_fit_ll": sp_ref, "travel_time": times,
           "seconds": round(time.time() - t0)}
    for v in out["models"].values():
        sp_ = v["spec"]; v["spec"] = {"kind": sp_[0], "net": sp_[1], "mult": R.MULTS[sp_[2]] if sp_[2] is not None else None,
                                       "param": sp_[3]}
    return out


def show(o):
    print(f"\n=== {o['label']}: {o['stations']} stations, {o['trips']['test']} test trips; network {o['network']}")
    print("Models (best on FIT month; LL per trip in TEST month):")
    for k, v in o["models"].items():
        print(f"  {k:42s} param={v['spec']['param']} beta={v['beta']:.3f} fit={v['ll_fit']:.4f} test={v['ll_test']:.4f}"
              f" cross {v['cross_obs']:.3f}/{v['cross_pred']:.3f}")
    print("Bootstrap (95% CI over origin stations):")
    for k, v in o["bootstrap"].items():
        print(f"  {k:84s} {v['gain_LL_per_trip']:+.4f} [{v['CI95'][0]:+.4f}, {v['CI95'][1]:+.4f}]")
    print("Stable PI, fit-month LL by theta (untyped / typed), old-clamp pairs:")
    for th in THETAS:
        p, q = o["pi_profile"]["base"][th], o["pi_profile"]["base typed"][th]
        print(f"  theta={th:6.0f} fit {p['ll_fit']:.4f} / {q['ll_fit']:.4f}   clamped pairs {p['pairs_clamped_old']:.3f} trips {p['trips_clamped_old']:.3f}")
    print("  SP fit LL (base):", o["sp_fit_ll"]["base"])
    print("Travel times (R2 test: all / cross river / same bank):")
    for k, v in o["travel_time"].items():
        print(f"  {k:32s} theta={v['theta']} {v['all']['R2']:.3f} / {v['cross_river']['R2']:.3f} / {v['same_bank']['R2']:.3f}")


if __name__ == "__main__":
    G0 = load_osm(sys.argv[1])
    o = run(G0, sys.argv[2], sys.argv[3], sys.argv[4])
    show(o)
    json.dump(o, open(sys.argv[5], "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=str)
