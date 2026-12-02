"""
run_eod_rival.py — Rival igual de flexible para E1: camino más corto con un coste por cruce.

La energía libre F_θ incluye −(1/θ)·log P_ref a lo largo del camino, con P_ref = 1/grado de salida: es
decir, un coste de (1/θ)·log(grado) por cada nodo atravesado. Cuando θ → ∞, F_θ tiende al camino más
corto con ese coste por cruce, sin sumar caminos. Si la ventaja de la integral de caminos viniera solo
de ese término, este rival la igualaría. Mismo θ ajustable, misma partición, mismo bootstrap.

    python run_eod_rival.py <modo> <shapefile>
"""
import json
import os
import sys

import numpy as np

import run_eod as E
from run_osm import RSP, dist_sp


def main(modo, shp):
    v, cells, _ = E.preparar(modo)
    import h3
    from dataclasses import replace
    from scipy.spatial import cKDTree
    cid = {c: k for k, c in enumerate(cells)}; nc = len(cells)
    lat, lng = np.array([h3.cell_to_latlng(c) for c in cells]).T
    G = E.construir(E.leer_vias(shp, E.BBOX), modo)
    S = E.km(lat, lng); d, j = cKDTree(G.xy).query(S, k=4)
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
    Ttr, Tte = counts(v[v.ajuste]), counts(v[~v.ajuste])
    deg = np.bincount(G.r, minlength=G.n)
    rsp = RSP(G.net(), nodes, G.n)
    cands = {"Camino más corto": {None: dist_sp(G.net(), nodes, G.n)},
             "Camino más corto + coste por cruce": {th: dist_sp((G.r, G.c, G.L + np.log(deg[G.r]) / th), nodes, G.n) for th in E.THETAS},
             "Integral de caminos": {th: rsp.F(th) for th in E.THETAS}}
    res, llo = {}, {}
    for name, opts in cands.items():
        ll_tr, key, b, A, Cc = E.best(opts, Ttr)
        lo = E.ll_per_origin(E.probs(Cc, A, b), Tte); llo[name] = lo
        res[name] = {"theta": key, "beta": float(b), "LL_prueba": float(lo.sum() / Tte.sum())}
    rng = np.random.default_rng(0); w = Tte.sum(1); idx = [rng.integers(0, nc, nc) for _ in range(1000)]
    boot = {}
    for a, c in [("Integral de caminos", "Camino más corto + coste por cruce"),
                 ("Camino más corto + coste por cruce", "Camino más corto")]:
        dd = llo[a] - llo[c]
        boot[f"{a} − {c}"] = {"mejora": float(dd.sum() / w.sum()),
                              "IC95": [float(x) for x in np.percentile([dd[i].sum() / w[i].sum() for i in idx], [2.5, 97.5])]}
    out = {"modo": modo, "modelos": res, "bootstrap": boot}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    json.dump(out, open(os.path.join(E.HERE, f"res_eod_rival_{modo.replace(' ', '_')}.json"), "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
