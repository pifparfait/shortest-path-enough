"""
r2_gps.py — R2: ¿qué modelo explica mejor las rutas GPS reales, paso a paso? Protocolo en PROTOCOLO.md.

    python r2_gps.py boston bici
    python r2_gps.py concepcion "a pie" | bici | auto

Modelos: camino más corto con desvío aleatorio ε (con y sin tipo de vía) frente a la integral de caminos
π(i→j) = W(i,j)·Z(j,d)/Z(i,d) (con y sin tipo de vía). Log-verosimilitud por paso en trazas de prueba.
"""
import glob
import itertools
import json
import os
import re
import sys
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "codigo", "bluebikes"))
sys.path.insert(0, os.path.join(HERE, "..", "gran_concepcion"))

THETAS = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)  # enmienda 2: desde 0,5
EPS = np.round(np.geomspace(0.005, 0.9, 34), 4)  # enmienda 2: hasta 0,9
VEL = {"a pie": (2.5, 7.0), "bici": (8.0, 30.0), "auto": (30.0, 200.0)}
SNAP, GAP, SEED = 0.025, 0.300, 2015
PT = re.compile(rb'<trkpt lat="([-\d.]+)" lon="([-\d.]+)">\s*<time>([^<]+)</time>')


def leer_trazas(carpeta):
    import datetime as dt
    segs = []
    for f in sorted(glob.glob(os.path.join(carpeta, "**", "p*.gpx"), recursive=True)):
        raw = open(f, "rb").read()
        for trk in raw.split(b"<trk>")[1:]:
            for seg in trk.split(b"<trkseg>")[1:]:
                pts = PT.findall(seg)
                if len(pts) < 10:
                    continue
                lat = np.array([float(a) for a, _, _ in pts]); lng = np.array([float(b) for _, b, _ in pts])
                t = np.array([dt.datetime.fromisoformat(c.decode().replace("Z", "+00:00")).timestamp() for _, _, c in pts])
                segs.append((lat, lng, t))
    return segs


def cortar(segs, km):
    """Corta por huecos de más de 60 s o saltos de más de 200 m; devuelve trozos con su velocidad mediana."""
    out = []
    for lat, lng, t in segs:
        xy = km(lat, lng)
        d = np.hypot(*np.diff(xy, axis=0).T); dtt = np.diff(t)
        brk = np.where((dtt > 60) | (dtt <= 0) | (d > 0.2))[0]
        for a, b in zip(np.r_[0, brk + 1], np.r_[brk + 1, len(t)]):
            if b - a >= 10:
                dd, tt = d[a:b - 1], dtt[a:b - 1]
                v = np.median(dd / np.maximum(tt, 1e-9) * 3600)
                out.append((xy[a:b], float(v), float(dd.sum())))
    return out


def emparejar(xy, tree, M, cache):
    dist, nn = tree.query(xy)
    seq = [int(n) for n, d in zip(nn, dist) if d <= SNAP]
    seq = [n for k, n in enumerate(seq) if k == 0 or n != seq[k - 1]]
    rutas, cur = [], seq[:1]
    for u, v in zip(seq[:-1], seq[1:]):
        if M[u, v] > 0:
            cur.append(v); continue
        key = (u, v)
        if key not in cache:
            D, P = dijkstra(M, indices=u, limit=GAP, return_predecessors=True)
            if np.isfinite(D[v]):
                path = [v]
                while path[-1] != u:
                    path.append(int(P[path[-1]]))
                cache[key] = path[::-1][1:]
            else:
                cache[key] = None
        if cache[key] is None:
            rutas.append(cur); cur = [v]
        else:
            cur += cache[key]
    rutas.append(cur)
    return [sin_retrocesos(r) for r in rutas]


def sin_retrocesos(r):
    """Enmienda 2: quita los retrocesos inmediatos i → j → i (ruido del GPS al emparejar)."""
    st = []
    for v in r:
        if len(st) >= 2 and st[-2] == v:
            st.pop()
        elif not st or st[-1] != v:
            st.append(v)
    return st


def red(ciudad, modo):
    if ciudad == "boston":
        from osm_network import load_osm
        from geo import km
        G = load_osm(os.path.join(HERE, "..", "codigo", "bluebikes", "data", "osm.osm.gz"))
        grid = {"ciclovía": (0.8, 1.0), "arterial": (1.0, 1.5), "peatonal": (1.0, 1.5), "contrasentido": (1.0, 2.0, 4.0)}
        return G, km, grid
    from red_concepcion import construir, leer_vias, km
    import run_eod
    shp = os.path.expanduser("~/Documents/santiago_synthetic_population_v2/data/osm/raw/chile-250101-free-shp/gis_osm_roads_free_1.shp")
    return construir(leer_vias(shp, run_eod.BBOX), modo), km, run_eod.GRID[modo]


def ll_pi(G, cost, theta, routes, dests):
    n = G.n; deg = np.bincount(G.r, minlength=n)
    w = np.exp(-np.log(deg[G.r]) - theta * cost)
    W = sp.csr_matrix((w, (G.r, G.c)), shape=(n, n))
    lu = splu((sp.identity(n, format="csc") - W).tocsc())
    ud = np.unique(dests); col = {d: k for k, d in enumerate(ud)}
    E = np.zeros((n, len(ud))); E[ud, np.arange(len(ud))] = 1
    Z = lu.solve(E)
    out = []
    for r, d in zip(routes, dests):
        a, b = np.array(r[:-1]), np.array(r[1:]); k = col[d]
        p = np.asarray(W[a, b]).ravel() * Z[b, k] / np.maximum(Z[a, k], 1e-300)
        out.append(np.log(np.maximum(p, 1e-300)).sum())
    return np.array(out)


def ll_sp(G, cost, eps_grid, routes, dests):
    n = G.n
    MT = sp.csr_matrix((cost, (G.c, G.r)), shape=(n, n))      # grafo invertido: distancia hasta d
    ud = np.unique(dests); col = {d: k for k, d in enumerate(ud)}
    D = dijkstra(MT, indices=ud).T                              # D[i, k] = coste i → d_k
    deg = np.bincount(G.r, minlength=n)
    adj = sp.csr_matrix((cost, (G.r, G.c)), shape=(n, n))
    res = {e: [] for e in eps_grid}
    for r, d in zip(routes, dests):
        k = col[d]; on = []; ns = []
        for i, j in zip(r[:-1], r[1:]):
            row = adj.indices[adj.indptr[i]:adj.indptr[i + 1]]; c = adj.data[adj.indptr[i]:adj.indptr[i + 1]]
            best = np.isclose(c + D[row, k], D[i, k], rtol=1e-9, atol=1e-9)
            on.append(j in set(row[best])); ns.append(max(best.sum(), 1))
        on, ns = np.array(on), np.array(ns); dg = deg[np.array(r[:-1])]
        for e in eps_grid:
            p = np.where(on, (1 - e) / ns, 0) + e / dg
            res[e].append(np.log(np.maximum(p, 1e-300)).sum())
    return {e: np.array(v) for e, v in res.items()}


def main(ciudad, modo):
    t0 = time.time()
    G, km, grid = red(ciudad, modo)
    mults = [dict(zip(grid, v)) for v in itertools.product(*grid.values())]
    segs = cortar(leer_trazas(os.path.join(HERE, "data", f"gps_{ciudad}")), km)
    lo, hi = VEL[modo]
    segs = [s for s in segs if lo <= s[1] <= hi]
    tree = cKDTree(G.xy); M = sp.csr_matrix((G.L, (G.r, G.c)), shape=(G.n, G.n)); cache = {}
    routes = []
    for xy, v, dist in segs:
        for r in emparejar(xy, tree, M, cache):
            if len(r) >= 11:
                Lr = sum(M[a, b] for a, b in zip(r[:-1], r[1:]))
                if Lr >= 0.5:
                    routes.append(r)
    dests = [r[-1] for r in routes]
    nsteps = np.array([len(r) - 1 for r in routes])
    perm = np.random.default_rng(SEED).permutation(len(routes))
    tr = np.zeros(len(routes), bool); tr[perm[: len(routes) // 2]] = True
    out = {"ciudad": ciudad, "modo": modo, "red": G.info, "trozos_gps_del_modo": len(segs), "rutas": len(routes),
           "pasos": {"ajuste": int(nsteps[tr].sum()), "prueba": int(nsteps[~tr].sum())},
           "km_medios": float(np.mean([sum(M[a, b] for a, b in zip(r[:-1], r[1:])) for r in routes])) if routes else 0}
    print(f"[{ciudad} {modo}] {len(routes)} rutas, {nsteps.sum()} pasos ({time.time()-t0:.0f} s)", flush=True)
    if len(routes) < 20:
        out["nota"] = "menos de 20 rutas: no se estima"
        return out
    llr = {}
    cands = {"Camino más corto + desvío": [None], "Camino más corto + desvío + tipo de vía": mults,
             "Integral de caminos": [None], "Integral de caminos + tipo de vía": mults}
    res = {}
    for name, ms in cands.items():
        best = None
        for m in ms:
            cost = G.net(m)[2]
            if name.startswith("Camino"):
                L = ll_sp(G, cost, EPS, routes, dests)
                for e, v in L.items():
                    s = v[tr].sum() / nsteps[tr].sum()
                    if best is None or s > best[0]:
                        best = (s, {"epsilon": float(e), "multiplicadores": m}, v)
            else:
                for th in THETAS:
                    v = ll_pi(G, cost, th, routes, dests); s = v[tr].sum() / nsteps[tr].sum()
                    if best is None or s > best[0]:
                        best = (s, {"theta": th, "multiplicadores": m}, v)
        s, par, v = best; llr[name] = v
        res[name] = {**par, "LL_por_paso_ajuste": float(s), "LL_por_paso_prueba": float(v[~tr].sum() / nsteps[~tr].sum())}
        print(f"  {name}: {res[name]}", flush=True)
    out["modelos"] = res
    rng = np.random.default_rng(0); te = np.where(~tr)[0]; boot = {}
    for a, b in [("Integral de caminos", "Camino más corto + desvío"),
                 ("Integral de caminos + tipo de vía", "Camino más corto + desvío + tipo de vía"),
                 ("Integral de caminos + tipo de vía", "Integral de caminos")]:
        d = llr[a][te] - llr[b][te]; ns = nsteps[te]
        bs = [d[i].sum() / ns[i].sum() for i in (rng.integers(0, len(te), len(te)) for _ in range(1000))]
        boot[f"{a} − {b}"] = {"mejora_LL_por_paso": float(d.sum() / ns.sum()), "IC95": [float(x) for x in np.percentile(bs, [2.5, 97.5])],
                              "razon_verosimilitud_por_ruta_mediana": float(np.exp(np.median(d)))}
    out["bootstrap"] = boot
    out["segundos"] = round(time.time() - t0)
    return out


if __name__ == "__main__":
    ciudad, modo = sys.argv[1], sys.argv[2]
    r = main(ciudad, modo)
    json.dump(r, open(os.path.join(HERE, f"r2_{ciudad}_{modo.replace(' ', '_')}.json"), "w"), ensure_ascii=False, indent=2, default=str)
    print(json.dumps({k: v for k, v in r.items() if k != "red"}, ensure_ascii=False, indent=1, default=str))
