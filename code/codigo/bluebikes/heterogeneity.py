"""
heterogeneity.py — Do different kinds of riders have different route/destination preferences, and does a
model fitted per group predict that group's destinations better than one pooled model?

Groups (Bluebikes, fit July 2026, test August 2026): members vs casual riders; classic vs electric bikes.
Models (OSM network, stable F): SP + road type, SP + log-degree penalty + road type, PI + road type.
For each group, two versions of every model:
  - GROUP: road-type multipliers, θ or λ, and β chosen on that group's fit trips;
  - POOLED: those parameters chosen on all fit trips (A_d is always re-fitted on the group's trips).
Gain of GROUP over POOLED on the group's test trips, 95 % CI by bootstrap of origin stations.

Second part (review minor 13): where does the pooled PI + type gain over the two SP rivals come from?
Test log-likelihood gain by shortest-path distance band and by river crossing.

    python heterogeneity.py data/osm.osm.gz        -> res_heterogeneity.json
"""
from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time

import numpy as np

import bluebikes_model as bm
import robustness as RB
import run_osm as R
from osm_network import load_osm
from rsp_stable import log_zh_stable

THETAS = (8.0, 16.0, 32.0, 64.0, 128.0, 256.0)
LAMBDAS = tuple(round(1.0 / t, 6) for t in (256.0, 128.0, 64.0, 32.0, 16.0, 8.0))
GROUPS = {"all": lambda t: np.ones(len(t), bool),
          "member": lambda t: (t.member_casual == "member").values,
          "casual": lambda t: (t.member_casual == "casual").values,
          "classic bike": lambda t: (t.rideable_type == "classic_bike").values,
          "electric bike": lambda t: (t.rideable_type == "electric_bike").values}
CTX: dict = {}


def cost_matrix(spec):
    kind, k, p = spec
    N = CTX["nets"]["base"]; cost = RB.edge_cost("base", k)
    if kind == "pi":
        return -log_zh_stable(N["r"], N["c"], cost, N["n"], N["nodes"], p) / p
    extra = None if kind == "sp" else p * np.log(np.bincount(N["r"], minlength=N["n"])[N["r"]])
    return RB.dist_sp_cost(N, cost, extra)


def task(spec):
    Cc = cost_matrix(spec); Cc = np.where(np.isfinite(Cc), Cc, 1e3)
    out = {}
    for g, (Ttr, Tte) in CTX["T"].items():
        rows = []
        for b in R.BETAS:
            A = bm.fit_dest(Cc, Ttr, b); ll, _ = bm.loglik_dest(Cc, A, b, Ttr)
            lo, _ = R.per_origin(Cc, A, b, Tte)
            rows.append((float(ll), lo))
        out[g] = rows
    return spec, out


def main(path, procs=14):
    t0 = time.time()
    G0 = load_osm(path)
    tr, te = bm.load_trips("202607"), bm.load_trips("202608")
    st = bm.stations(tr, te); st = st.loc[sorted(set(tr.start_station_id) & set(te.start_station_id))]
    H, nodes, _ = R.attach_stations(G0, st)
    sid = {s: k for k, s in enumerate(st.index)}; ns = len(st)
    r, c, Lk, kinds = RB.with_kinds(H)
    RB.CTX.update(nets={"base": dict(r=r, c=c, Lk=Lk, kinds=kinds, n=H.n, nodes=nodes)}, mults=R.MULTS)
    T = {g: (bm.od_counts(tr[f(tr)], sid, ns), bm.od_counts(te[f(te)], sid, ns)) for g, f in GROUPS.items()}
    CTX.update(T=T, nets=RB.CTX["nets"])
    print({g: (int(a.sum()), int(b.sum())) for g, (a, b) in T.items()}, flush=True)
    ks = list(range(len(R.MULTS)))
    specs = [("pi", k, th) for k in ks for th in THETAS] + [("sp", k, None) for k in ks] + \
            [("sp_logdeg", k, lam) for k in ks for lam in LAMBDAS]
    res = {}
    with mp.get_context("fork").Pool(procs) as pool:
        for i, (s, o) in enumerate(pool.imap_unordered(task, specs)):
            res[s] = o
            if (i + 1) % 50 == 0:
                print(f"  {i+1}/{len(specs)} ({time.time()-t0:.0f} s)", flush=True)

    fam = {"SP + road type": "sp", "SP + log-degree penalty + road type": "sp_logdeg", "PI + road type": "pi"}

    def select(kind, g):
        """(spec, beta index) maximising the fit LL of group g."""
        return max(((s, bi) for s in res if s[0] == kind for bi in range(len(R.BETAS))),
                   key=lambda t: res[t[0]][g][t[1]][0])

    def describe(s, bi):
        return {"mult": R.MULTS[s[1]], "theta_or_lambda": s[2], "beta": float(R.BETAS[bi])}

    rng = np.random.default_rng(0); idx = [rng.integers(0, ns, ns) for _ in range(1000)]

    def boot(d, w):
        return {"gain": float(d.sum() / w.sum()),
                "CI95": [float(x) for x in np.percentile([d[i].sum() / w[i].sum() for i in idx], [2.5, 97.5])]}

    groups = {}
    for g in GROUPS:
        if g == "all":
            continue
        w = T[g][1].sum(1); groups[g] = {"trips_fit": int(T[g][0].sum()), "trips_test": int(T[g][1].sum()), "models": {}}
        for name, kind in fam.items():
            sg, bg = select(kind, g); sp_, bp = select(kind, "all")
            lo_g = res[sg][g][bg][1]; lo_p = res[sp_][g][bp][1]
            groups[g]["models"][name] = {"group_params": describe(sg, bg), "pooled_params": describe(sp_, bp),
                                         "test_LL_group": float(lo_g.sum() / w.sum()), "test_LL_pooled": float(lo_p.sum() / w.sum()),
                                         "group_minus_pooled": boot(lo_g - lo_p, w)}
        lo = {n: res[select(k, g)[0]][g][select(k, g)[1]][1] for n, k in fam.items()}
        groups[g]["PI - SP (both group-fitted)"] = boot(lo["PI + road type"] - lo["SP + road type"], w)
        groups[g]["PI - SP log-degree (both group-fitted)"] = boot(lo["PI + road type"] - lo["SP + log-degree penalty + road type"], w)

    # --- where the pooled gain comes from: per (o, d) cell, by SP distance band and river crossing
    Ttr, Tte = T["all"]; side = st.side.values
    D = RB.dist_sp_cost(RB.CTX["nets"]["base"], RB.edge_cost("base", None))
    logP = {}
    for name, kind in fam.items():
        s, bi = select(kind, "all")
        Cc = np.where(np.isfinite(C := cost_matrix(s)), C, 1e3); b = R.BETAS[bi]
        A = bm.fit_dest(Cc, Ttr, b); _, P = bm.loglik_dest(Cc, A, b, Ttr)
        logP[name] = np.log(np.maximum(P, 1e-300))
    bands = [(0, 1), (1, 2), (2, 3), (3, 5), (5, 100)]
    cross = side[:, None] != side[None, :]
    split = {}
    for rival in ("SP + road type", "SP + log-degree penalty + road type"):
        dl = (logP["PI + road type"] - logP[rival]) * Tte
        tab = {}
        for lo_, hi in bands:
            for cr, lab in ((False, "same bank"), (True, "crosses river")):
                m = (D >= lo_) & (D < hi) & (cross == cr)
                if Tte[m].sum() > 0:
                    tab[f"{lo_}-{hi} km, {lab}"] = {"test_trips": int(Tte[m].sum()),
                                                    "gain_per_trip_in_cell": float(dl[m].sum() / Tte[m].sum()),
                                                    "share_of_total_gain": float(dl[m].sum() / dl.sum()) if dl.sum() != 0 else None}
        split[f"PI + road type vs {rival}"] = {"total_gain_per_trip": float(dl.sum() / Tte.sum()), "by_band": tab}

    out = {"groups": groups, "where_gain_comes_from": split, "seconds": round(time.time() - t0)}
    print(json.dumps(out, indent=1, default=str))
    json.dump(out, open("res_heterogeneity.json", "w"), indent=2, default=str)


if __name__ == "__main__":
    main(sys.argv[1])
