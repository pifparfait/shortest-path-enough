"""
run_eod.py — Validación de la integral de caminos con viajes reales de la EOD 2015 del Gran Concepción.

    python run_eod.py <modo> <shapefile de vías OSM> [salida.json]      # modo: "a pie" | "bici" | "auto"

Repite la prueba B de Bluebikes (elección de destino fuera de muestra) y la prueba A (tiempos), por modo,
sobre la red real de calles. Protocolo fijado en PROTOCOLO.md antes de ver resultados.
"""
from __future__ import annotations

import itertools
import json
import os
import sys
import time

import h3
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "codigo", "bluebikes"))
from run_osm import RSP, dist_sp  # noqa: E402  (mismo propagador y Dijkstra que Bluebikes)
from red_concepcion import construir, leer_vias, km  # noqa: E402

BBOX = (-73.25, -37.2, -72.75, -36.6)
RES = {"a pie": 9, "bici": 8, "auto": 8}
THETAS = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
BETAS = np.round(np.geomspace(0.01, 5.0, 28), 5)
GRID = {
    "a pie": {"arterial": (1.0, 1.5), "peatonal": (0.8, 1.0)},
    "bici": {"ciclovía": (0.8, 1.0), "arterial": (1.0, 1.5), "peatonal": (1.0, 1.5), "contrasentido": (1.0, 2.0, 4.0)},
    "auto": {"autopista": (0.4, 0.6, 1.0), "arterial": (0.6, 0.8, 1.0)},
}
SEED = 2015
ALPHA = 0.5      # pseudo-cuenta de llegadas por celda al ajustar A_d


def mults(modo):
    g = GRID[modo]
    return [dict(zip(g, v)) for v in itertools.product(*g.values())]


def fit_dest(C, T, beta, alpha=ALPHA):
    """Modelo con restricción en destino (como Bluebikes), con alpha llegadas extra por celda."""
    K = np.exp(-beta * C); np.fill_diagonal(K, 0)
    Oi = T.sum(1); Dj = T.sum(0) + alpha
    A = Dj.copy()
    for _ in range(200):
        pred = A * (K.T @ (Oi / np.maximum(K @ A, 1e-300)))
        A = A * Dj / np.maximum(pred, 1e-300)
    return A


def probs(C, A, beta):
    K = np.exp(-beta * C); np.fill_diagonal(K, 0)
    P = K * A[None, :]
    return P / np.maximum(P.sum(1, keepdims=True), 1e-300)


def ll_per_origin(P, T):
    return (T * np.log(np.maximum(P, 1e-300))).sum(1)


def best(C_opts, Ttr, zero=False):
    out = None
    for key, C in C_opts.items():
        Cc = np.where(np.isfinite(C), C, 1e3)
        for b in ([0.0] if zero else BETAS):
            A = fit_dest(Cc, Ttr, b)
            ll = ll_per_origin(probs(Cc, A, b), Ttr).sum() / Ttr.sum()
            if out is None or ll > out[0]:
                out = (ll, key, b, A, Cc)
    return out


def preparar(modo):
    v = pd.read_parquet(os.path.join(HERE, "data", "eod_viajes.parquet"))
    v = v[v.modo == modo].copy()
    r = RES[modo]
    v["oc"] = [h3.latlng_to_cell(a, b, r) for a, b in zip(v.olat, v.olng)]
    v["dc"] = [h3.latlng_to_cell(a, b, r) for a, b in zip(v.dlat, v.dlng)]
    n_all = len(v)
    v = v[v.oc != v.dc]
    hog = np.sort(v.hogar.unique())
    perm = np.random.default_rng(SEED).permutation(len(hog))
    ajuste = set(hog[perm[: len(hog) // 2]])
    v["ajuste"] = v.hogar.isin(ajuste)
    cells = sorted(set(v.oc) | set(v.dc))
    return v, cells, n_all


def run(modo, shp, B=1000):
    t0 = time.time()
    v, cells, n_all = preparar(modo)
    cid = {c: k for k, c in enumerate(cells)}; nc = len(cells)
    lat, lng = np.array([h3.cell_to_latlng(c) for c in cells]).T
    G = construir(leer_vias(shp, BBOX), modo)
    # cada celda es un nodo propio unido a las intersecciones a menos de 150 m (al menos la más cercana)
    from dataclasses import replace
    S = km(lat, lng); d, j = cKDTree(G.xy).query(S, k=4)
    R, C, L = [], [], []
    for s in range(nc):
        for q in range(4):
            if q == 0 or d[s, q] <= 0.15:
                u, w, l = G.n + s, int(j[s, q]), max(float(d[s, q]), 1e-3)
                R += [u, w]; C += [w, u]; L += [l, l]
    G = replace(G, lat=np.r_[G.lat, lat], lng=np.r_[G.lng, lng], xy=np.r_[G.xy, S], r=np.r_[G.r, R],
                c=np.r_[G.c, C], L=np.r_[G.L, L], kind=np.r_[G.kind, ["conector"] * len(R)],
                bridge=np.r_[G.bridge, [False] * len(R)])
    nodes = G.n - nc + np.arange(nc)

    def counts(df):
        T = np.zeros((nc, nc)); np.add.at(T, (df.oc.map(cid).values, df.dc.map(cid).values), 1); return T
    tr, te = v[v.ajuste], v[~v.ajuste]
    Ttr, Tte = counts(tr), counts(te)
    out = {"modo": modo, "resolucion_h3": RES[modo], "celdas": nc, "red": G.info,
           "viajes": {"modo_total": n_all, "intracelda_excluidos": n_all - len(v), "ajuste": int(Ttr.sum()), "prueba": int(Tte.sum())},
           "hogares": {"ajuste": int(tr.hogar.nunique()), "prueba": int(te.hogar.nunique())},
           "celda_a_nodo_m": {"mediana": float(np.median(d[:, 0]) * 1000), "p95": float(np.percentile(d[:, 0], 95) * 1000)}}
    print(f"[{modo}] {nc} celdas, {int(Ttr.sum())}/{int(Tte.sum())} viajes, red {G.info['nodos']} nodos ({time.time()-t0:.0f} s)", flush=True)

    base = G.net(); rsp = RSP(base, nodes, G.n)
    FE = {th: rsp.F_EL(th) for th in THETAS}
    D_sp = dist_sp(base, nodes, G.n)
    D_eu = np.sqrt(((S[:, None] - S[None]) ** 2).sum(-1))
    print(f"[{modo}] distancias base listas ({time.time()-t0:.0f} s)", flush=True)
    MS = mults(modo)
    sp_t, rsp_t = {}, {}
    for k, m in enumerate(MS):
        net_m = G.net(m); sp_t[k] = dist_sp(net_m, nodes, G.n); Rm = RSP(net_m, nodes, G.n)
        for th in THETAS:
            rsp_t[(k, th)] = Rm.F(th)
    print(f"[{modo}] variantes por tipo de vía listas ({time.time()-t0:.0f} s)", flush=True)

    cands = {"Sin distancia": ({None: np.zeros((nc, nc))}, True), "Euclídea": ({None: D_eu}, False),
             "Camino más corto": ({None: D_sp}, False), "Integral de caminos": ({th: FE[th][0] for th in THETAS}, False),
             "Camino más corto + tipo de vía": (sp_t, False), "Integral de caminos + tipo de vía": (rsp_t, False)}
    res, llo = {}, {}
    for name, (opts, zero) in cands.items():
        ll_tr, key, b, A, Cc = best(opts, Ttr, zero)
        lo = ll_per_origin(probs(Cc, A, b), Tte); llo[name] = lo
        typed = "tipo" in name
        th = key[1] if isinstance(key, tuple) else (None if typed else key)
        mult = MS[key[0]] if isinstance(key, tuple) else (MS[key] if typed else None)
        res[name] = {"theta": th, "beta": float(b), "multiplicadores": mult,
                     "loglik_por_viaje_ajuste": float(ll_tr), "loglik_por_viaje_prueba": float(lo.sum() / Tte.sum())}
    out["B_destinos"] = res

    rng = np.random.default_rng(0); w = Tte.sum(1)
    idx = [rng.integers(0, nc, nc) for _ in range(B)]
    comps = [("Camino más corto", "Euclídea"), ("Integral de caminos", "Camino más corto"),
             ("Integral de caminos + tipo de vía", "Camino más corto + tipo de vía"),
             ("Integral de caminos + tipo de vía", "Integral de caminos"),
             ("Camino más corto + tipo de vía", "Camino más corto")]
    out["bootstrap"] = {}
    for a, c in comps:
        dd = llo[a] - llo[c]
        bs = [dd[i].sum() / max(w[i].sum(), 1) for i in idx]
        out["bootstrap"][f"{a} − {c}"] = {"mejora_LL_por_viaje": float(dd.sum() / w.sum()),
                                          "IC95": [float(x) for x in np.percentile(bs, [2.5, 97.5])]}

    n_plac = int(os.environ.get("PLACEBO", "10")); plac = []
    for s in range(n_plac):
        kind_p = G.kind[np.random.default_rng(100 + s).permutation(len(G.kind))]
        opts = {}
        for k, m in enumerate(MS):
            mm = np.array([m.get(x, 1.0) for x in kind_p]); Rm = RSP((G.r, G.c, G.L * mm), nodes, G.n)
            for th in THETAS:
                opts[(k, th)] = Rm.F(th)
        _, key, b, A, Cc = best(opts, Ttr)
        lo = ll_per_origin(probs(Cc, A, b), Tte)
        plac.append(float((lo - llo["Integral de caminos"]).sum() / w.sum()))
        print(f"[{modo}] placebo {s+1}/{n_plac}: {plac[-1]:+.4f}", flush=True)
    if n_plac:
        real = out["bootstrap"]["Integral de caminos + tipo de vía − Integral de caminos"]["mejora_LL_por_viaje"]
        out["placebo_tipo_de_via"] = {"mejora_real": real, "mejoras_placebo": plac, "real_supera_todos": bool(real > max(plac))}

    # Prueba A: minutos declarados frente a la impedancia, recta ajustada en hogares de ajuste
    def eval_t(D, df):
        x = D[df.oc.map(cid).values, df.dc.map(cid).values]; y = df.minutos.values
        ok = np.isfinite(x) & np.isfinite(y) & (y > 0) & (y < 240)
        return x[ok], y[ok]
    resA = {}
    for name, opts in {"Euclídea": {None: D_eu}, "Camino más corto": {None: D_sp},
                       "Integral de caminos (longitud esperada)": {th: FE[th][1] for th in THETAS}}.items():
        bestA = None
        for th, D in opts.items():
            x, y = eval_t(D, tr); X = np.column_stack([np.ones_like(x), x])
            bb = np.linalg.lstsq(X, y, rcond=None)[0]; r2 = 1 - np.sum((y - X @ bb) ** 2) / np.sum((y - y.mean()) ** 2)
            if bestA is None or r2 > bestA[0]:
                bestA = (r2, th, bb, D)
        _, th, bb, D = bestA
        x, y = eval_t(D, te); pred = bb[0] + bb[1] * x
        resA[name] = {"theta": th, "min_por_km": float(bb[1]), "R2_prueba": float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)),
                      "MAE_min": float(np.mean(np.abs(y - pred))), "n": int(len(y))}
    out["A_tiempos"] = resA
    out["segundos"] = round(time.time() - t0)
    return out


def show(r):
    print(f"\n=== {r['modo']}: {r['celdas']} celdas H3 r{r['resolucion_h3']}, viajes ajuste/prueba {r['viajes']['ajuste']}/{r['viajes']['prueba']}"
          f" (intracelda excluidos {r['viajes']['intracelda_excluidos']}); celda→red mediana {r['celda_a_nodo_m']['mediana']:.0f} m")
    for k, v in r["B_destinos"].items():
        print(f"  {k:36s} θ={v['theta']} β={v['beta']:.3f} LL={v['loglik_por_viaje_prueba']:.4f}  {v['multiplicadores'] or ''}")
    for k, v in r["bootstrap"].items():
        print(f"  {k:70s} {v['mejora_LL_por_viaje']:+.4f} [{v['IC95'][0]:+.4f}, {v['IC95'][1]:+.4f}]")
    if "placebo_tipo_de_via" in r:
        p = r["placebo_tipo_de_via"]; print(f"  Placebo: real {p['mejora_real']:+.4f} vs barajado {np.round(p['mejoras_placebo'], 4)}")
    for k, v in r["A_tiempos"].items():
        print(f"  Tiempos {k:42s} θ={v['theta']} R²={v['R2_prueba']:.3f} MAE={v['MAE_min']:.1f} min (n={v['n']})")


if __name__ == "__main__":
    modo, shp = sys.argv[1], sys.argv[2]
    out = sys.argv[3] if len(sys.argv) > 3 else os.path.join(HERE, f"res_eod_{modo.replace(' ', '_')}.json")
    r = run(modo, shp); show(r)
    json.dump(r, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=str)
