"""
run_osm.py — Repeats the Bluebikes validation on the real bikeable OpenStreetMap network.

    python run_osm.py data/osm.osm.gz        # BBBike extract (or Overpass .json, or .osm)

Competing models (all with the same destination model, with A_d and β fitted in the fit month):
  1. No distance
  2. Euclidean (straight line)
  3. Shortest path through real streets
  4. Path integral through real streets (free energy F_θ)
  5. Shortest path with cost by road type      (Lagrangian: cycleway / quiet / arterial / pedestrian)
  6. Path integral with cost by road type
The multipliers by road type are chosen by likelihood in the fit month, like θ and β.

Outputs: resultados_osm.json and, on the console, the table of log-likelihood, river crossing, times and bootstrap CIs.
"""
from __future__ import annotations

import itertools
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

import bluebikes_model as bm
from osm_network import load_osm
from rsp_stable import log_zh_stable

HERE = os.path.dirname(os.path.abspath(__file__))
THETAS = (2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
BETAS = np.round(np.geomspace(0.05, 3.0, 22), 4)
MULTS = [dict(zip(("ciclovía", "arterial", "peatonal", "contrasentido"), v))
         for v in itertools.product((0.8, 1.0), (1.0, 1.5), (1.0, 1.5), (1.0, 2.0, 4.0))]


def map_stations(st, G):
    d, j = cKDTree(G.xy).query(bm.km(st.lat, st.lng))
    return j, d


def attach_stations(G, st, radius=0.06, kmax=4):
    """Adds each station as its own node, joined in both directions to the intersections within
    `radius` km (at least the nearest one, at most `kmax`). Returns the extended G and the station nodes."""
    from dataclasses import replace
    S = bm.km(st.lat, st.lng)
    d, j = cKDTree(G.xy).query(S, k=kmax)
    R, C, L = [], [], []
    for s in range(len(S)):
        for q in range(kmax):
            if q == 0 or d[s, q] <= radius:
                u, v, l = G.n + s, int(j[s, q]), max(float(d[s, q]), 1e-3)
                R += [u, v]; C += [v, u]; L += [l, l]
    H = replace(G, lat=np.r_[G.lat, st.lat.values], lng=np.r_[G.lng, st.lng.values], xy=np.r_[G.xy, S],
                r=np.r_[G.r, R], c=np.r_[G.c, C], L=np.r_[G.L, L],
                kind=np.r_[G.kind, ["conector"] * len(R)], bridge=np.r_[G.bridge, [False] * len(R)])
    return H, G.n + np.arange(len(S)), d[:, 0]


def dist_sp(net, nodes, n):
    r, c, L = net
    M = sp.csr_matrix((L, (r, c)), shape=(n, n))
    un = np.unique(nodes); u = {v: k for k, v in enumerate(un)}
    D = dijkstra(M, directed=True, indices=un)
    return D[[u[v] for v in nodes]][:, nodes]


class RSP:
    """Directed path integral: W = P_ref ∘ exp(-θ·cost), P_ref = 1/out-degree."""

    def __init__(self, net, nodes, n):
        self.r, self.c, self.L = net; self.nodes = nodes; self.n = n
        self.deg = np.bincount(self.r, minlength=n)
        self.un = np.unique(nodes); u = {v: k for k, v in enumerate(self.un)}
        self.cols = np.array([u[v] for v in nodes])

    def log_zh(self, theta, alpha=1.0):
        # Stable (potential-shifted) computation; the old np.maximum(Z, 1e-300) clamp capped F at 690.8/θ.
        return log_zh_stable(self.r, self.c, self.L, self.n, self.nodes, theta, alpha)

    def F(self, theta):
        return -self.log_zh(theta) / theta

    def F_EL(self, theta, eps=1e-3):
        a = self.log_zh(theta); b = self.log_zh(theta + eps)
        return -a / theta, -(b - a) / eps


def best_dest(C_opts, Ttr, zero=False):
    best = None
    for key, C in C_opts.items():
        Cc = np.where(np.isfinite(C), C, 1e3)
        for b in ([0.0] if zero else BETAS):
            A = bm.fit_dest(Cc, Ttr, b); ll, _ = bm.loglik_dest(Cc, A, b, Ttr)
            if best is None or ll > best[0]:
                best = (ll, key, b, A, Cc)
    return best


def per_origin(Cc, A, b, T):
    _, P = bm.loglik_dest(Cc, A, b, T)
    return (T * np.log(np.maximum(P, 1e-300))).sum(1), P


def run(G, train, test, label, B=1000, seed=0, with_types=True):
    t0 = time.time()
    tr, te = bm.load_trips(train), bm.load_trips(test)
    st = bm.stations(tr, te)
    st = st.loc[sorted(set(tr.start_station_id) & set(te.start_station_id))]
    G, nodes, dmap = attach_stations(G, st)
    sid = {s: k for k, s in enumerate(st.index)}; ns = len(st); side = st.side.values
    Ttr, Tte = bm.od_counts(tr, sid, ns), bm.od_counts(te, sid, ns)
    out = {"etiqueta": label, "estaciones": ns, "viajes": {"ajuste": int(Ttr.sum()), "prueba": int(Tte.sum())},
           "dist_estacion_a_nodo_m": {"mediana": float(np.median(dmap) * 1000), "p95": float(np.percentile(dmap, 95) * 1000)}}

    base = G.net()
    rsp = RSP(base, nodes, G.n)
    FE = {th: rsp.F_EL(th) for th in THETAS}
    D_sp = dist_sp(base, nodes, G.n)
    D_eu = bm.dist_euclid(st)
    print(f"  [{label}] distancias base listas ({time.time()-t0:.0f} s)")

    cands = {"Sin distancia": ({None: np.zeros((ns, ns))}, True),
             "Euclídea": ({None: D_eu}, False),
             "Camino más corto": ({None: D_sp}, False),
             "Integral de caminos": ({th: FE[th][0] for th in THETAS}, False)}
    if with_types:
        sp_t, rsp_t = {}, {}
        for k, m in enumerate(MULTS):
            net_m = G.net(m)
            sp_t[k] = dist_sp(net_m, nodes, G.n)
            R = RSP(net_m, nodes, G.n)
            for th in THETAS:
                rsp_t[(k, th)] = R.F(th)
        print(f"  [{label}] variantes por tipo de vía listas ({time.time()-t0:.0f} s)")
        cands["Camino más corto + tipo de vía"] = (sp_t, False)
        cands["Integral de caminos + tipo de vía"] = (rsp_t, False)

    resB, ll_o = {}, {}
    for name, (opts, zero) in cands.items():
        ll_tr, key, b, A, Cc = best_dest(opts, Ttr, zero)
        lo, P = per_origin(Cc, A, b, Tte)
        ll_o[name] = lo
        ce, obs_c, pred_c = bm.cross_share_error(P, Tte, side)
        typed = "tipo" in name
        th = key[1] if isinstance(key, tuple) else (None if typed else key)
        mult = MULTS[key[0]] if isinstance(key, tuple) else (MULTS[key] if typed else None)
        resB[name] = {"theta": th, "beta": float(b), "multiplicadores": mult,
                      "loglik_por_viaje_ajuste": float(ll_tr), "loglik_por_viaje_prueba": float(lo.sum() / Tte.sum()),
                      "cruce_observado": obs_c, "cruce_predicho": pred_c, "error_cruce_rio_por_origen": ce}
    out["B_destinos"] = resB

    rng = np.random.default_rng(seed); w = Tte.sum(1)
    idx = [rng.integers(0, ns, ns) for _ in range(B)]
    comps = [("Integral de caminos", "Euclídea"), ("Integral de caminos", "Camino más corto"),
             ("Camino más corto", "Euclídea")]
    if with_types:
        comps += [("Integral de caminos + tipo de vía", "Camino más corto + tipo de vía"),
                  ("Integral de caminos + tipo de vía", "Integral de caminos")]
    boot = {}
    for a, c in comps:
        d = ll_o[a] - ll_o[c]
        bs = [d[i].sum() / w[i].sum() for i in idx]
        boot[f"{a} − {c}"] = {"mejora_LL_por_viaje": float(d.sum() / w.sum()),
                              "IC95": [float(x) for x in np.percentile(bs, [2.5, 97.5])]}
    out["bootstrap"] = boot

    # Placebo: same multipliers, but with the road types shuffled between edges.
    # If "+ road type" does not clearly beat the placebo, the improvement is overfitting and not infrastructure.
    n_plac = int(os.environ.get("PLACEBO", "10")) if with_types else 0
    plac = []
    for s in range(n_plac):
        perm = np.random.default_rng(100 + s).permutation(len(G.kind))
        kind_p = G.kind[perm]
        opts = {}
        for k, m in enumerate(MULTS):
            mm = np.array([m.get(x, 1.0) for x in kind_p])
            R = RSP((G.r, G.c, G.L * mm), nodes, G.n)
            for th in THETAS:
                opts[(k, th)] = R.F(th)
        _, key, b, A, Cc = best_dest(opts, Ttr)
        lo, _ = per_origin(Cc, A, b, Tte)
        plac.append(float((lo - ll_o["Integral de caminos"]).sum() / w.sum()))
        print(f"  [{label}] placebo {s+1}/{n_plac}: {plac[-1]:+.4f}")
    if n_plac:
        real = boot["Integral de caminos + tipo de vía − Integral de caminos"]["mejora_LL_por_viaje"]
        out["placebo_tipo_de_via"] = {"mejora_real": real, "mejoras_placebo": plac,
                                      "real_supera_todos": bool(real > max(plac))}

    a_tr, a_te = bm.od_durations(tr, sid), bm.od_durations(te, sid)
    resA = {}
    for name, opts in {"Euclídea": {None: D_eu}, "Camino más corto": {None: D_sp},
                       "Integral de caminos (longitud esperada)": {th: FE[th][1] for th in THETAS}}.items():
        best = None
        for th, D in opts.items():
            x = D[a_tr.o, a_tr.d]; ok = np.isfinite(x)
            b = bm.fit_line(x[ok], a_tr["median"].values[ok], a_tr["size"].values[ok])
            r = bm.eval_line(b, x[ok], a_tr["median"].values[ok], a_tr["size"].values[ok])
            if best is None or r["R2"] > best[0]["R2"]:
                best = (r, th, b, D)
        _, th, b, D = best
        x = D[a_te.o, a_te.d]; cross = side[a_te.o] != side[a_te.d]
        y, ww = a_te["median"].values, a_te["size"].values
        resA[name] = {"theta": th, "min_por_km": float(b[1]), "todos": bm.eval_line(b, x, y, ww),
                      "cruzan_rio": bm.eval_line(b, x[cross], y[cross], ww[cross]),
                      "misma_orilla": bm.eval_line(b, x[~cross], y[~cross], ww[~cross])}
    out["A_tiempos"] = resA
    out["segundos"] = round(time.time() - t0)
    return out


def show(r):
    print(f"\n=== {r['etiqueta']}: {r['estaciones']} estaciones, {r['viajes']['prueba']} viajes de prueba; "
          f"estación→nodo mediana {r['dist_estacion_a_nodo_m']['mediana']:.0f} m")
    print("B. Destinos (LL por viaje en prueba; cruce del río obs/pred):")
    for k, v in r["B_destinos"].items():
        print(f"  {k:36s} θ={v['theta']} β={v['beta']:.3f} LL={v['loglik_por_viaje_prueba']:.4f} "
              f"cruce {v['cruce_observado']:.3f}/{v['cruce_predicho']:.3f}  {v['multiplicadores'] or ''}")
    print("Bootstrap (IC95 por estación de origen):")
    for k, v in r["bootstrap"].items():
        print(f"  {k:70s} {v['mejora_LL_por_viaje']:+.4f} [{v['IC95'][0]:+.4f}, {v['IC95'][1]:+.4f}]")
    if "placebo_tipo_de_via" in r:
        p = r["placebo_tipo_de_via"]
        print(f"Placebo tipo de vía: real {p['mejora_real']:+.4f} vs barajado {np.round(p['mejoras_placebo'], 4)}")
    print("A. Tiempos (R² prueba: todos / cruzan río / misma orilla):")
    for k, v in r["A_tiempos"].items():
        print(f"  {k:42s} θ={v['theta']} {v['todos']['R2']:.3f} / {v['cruzan_rio']['R2']:.3f} / {v['misma_orilla']['R2']:.3f}")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "data", "osm.json")
    G = load_osm(path)
    print("Red OSM:", json.dumps(G.info, ensure_ascii=False))
    res = {"red": G.info, "resultados": []}
    for a, b, lab in [("202607", "202608", "Julio 2026 → agosto 2026"), ("202407", "202608", "Julio 2024 → agosto 2026")]:
        r = run(G, a, b, lab); show(r); res["resultados"].append(r)
    out = os.environ.get("OUT", os.path.join(HERE, "resultados_osm.json"))
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=str)
