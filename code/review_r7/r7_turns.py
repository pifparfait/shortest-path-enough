"""
r7_turns.py (R7 (c): r1_conteos.py with the GPS-estimated theta_R added; same data, outputs to OUTD). Original docstring: R1: ¿predice la integral de caminos por qué brazos entran y salen los ciclistas en los
cruces con contador de Cambridge? Protocolo en PROTOCOLO.md. Parámetros fijados de antemano (no se
ajusta nada a los conteos).

    python r1_conteos.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import splu
from scipy.stats import spearmanr

HERE = os.path.join(os.environ["FEYNMAN_DIR"], "rutas"); OUTD = os.environ["OUTD"]
BB = os.path.join(HERE, "..", "codigo", "bluebikes")
sys.path.insert(0, BB)
import bluebikes_model as bm  # noqa: E402
from osm_network import load_osm  # noqa: E402
from run_osm import attach_stations  # noqa: E402

M_SP = {"ciclovía": 0.8, "arterial": 1.0, "peatonal": 1.5, "contrasentido": 4.0}
M_PI = {"ciclovía": 0.8, "arterial": 1.5, "peatonal": 1.5, "contrasentido": 4.0}
MODELOS = {"Camino más corto": ("sp", None, None), "Camino más corto + tipo de vía": ("sp", M_SP, None),
           "Integral de caminos": ("pi", None, 32.0), "Integral de caminos + tipo de vía": ("pi", M_PI, 64.0),
           "PI theta_R Boston (16)": ("pi", None, 16.0), "PI theta_R Concepcion (8)": ("pi", None, 8.0)}
SECT = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
RADIO = 0.030  # km: nodos que forman el cruce


def rumbo(dx, dy):
    ang = (np.degrees(np.arctan2(dx, dy)) + 360) % 360
    return SECT[int(((ang + 22.5) % 360) // 45)]


def flujos_sp(G, cost, nodes, T, edges):
    n = G.n
    M = sp.csr_matrix((cost, (G.r, G.c)), shape=(n, n))
    want = {(i, j): k for k, (i, j) in enumerate(edges)}
    out = np.zeros(len(edges))
    D, P = dijkstra(M, directed=True, indices=nodes, return_predecessors=True)
    for a in range(len(nodes)):
        acc = np.zeros(n)
        acc[nodes] += T[a]
        order = np.argsort(-np.where(np.isfinite(D[a]), D[a], -1))
        pred = P[a]
        for v in order:
            p = pred[v]
            if p >= 0 and acc[v] > 0:
                k = want.get((p, v))
                if k is not None:
                    out[k] += acc[v]
                acc[p] += acc[v]
    return out


def flujos_pi(G, cost, theta, nodes, T, edges):
    n = G.n
    deg = np.bincount(G.r, minlength=n)
    w = np.exp(-np.log(deg[G.r]) - theta * cost)
    W = sp.csr_matrix((w, (G.r, G.c)), shape=(n, n))
    lu = splu((sp.identity(n, format="csc") - W).tocsc())
    E = np.zeros((n, len(nodes))); E[nodes, np.arange(len(nodes))] = 1
    ZD = lu.solve(E)                      # Z(:, d)
    tails = sorted({i for i, _ in edges}); ti = {v: k for k, v in enumerate(tails)}
    Et = np.zeros((n, len(tails))); Et[tails, np.arange(len(tails))] = 1
    ZT = lu.solve(Et)                     # Z(:, i) para las colas de las aristas contadas
    Zod = ZD[nodes]                       # Z(o, d)
    Mx = np.where(Zod > 0, T / np.maximum(Zod, 1e-300), 0)
    out = np.zeros(len(edges))
    for k, (i, j) in enumerate(edges):
        out[k] = W[i, j] * (ZT[nodes, ti[i]] @ Mx @ ZD[j])
    return out


def main():
    G0 = load_osm(os.path.join(BB, "data", "osm.osm.gz"))
    tr = pd.concat([bm.load_trips("202607"), bm.load_trips("202608")])
    st = bm.stations(tr, tr)
    G, nodes, _ = attach_stations(G0, st)
    sid = {s: k for k, s in enumerate(st.index)}
    T = bm.od_counts(tr, sid, len(st)); np.fill_diagonal(T, 0)

    obs = pd.DataFrame(json.load(open(os.path.join(HERE, "data", "conteos", "miovision_bici_jul_ago_2026.json"))))
    obs["n"] = obs.n.astype(float)
    cruces = json.load(open(os.path.join(HERE, "data", "conteos", "cruces.json")))
    brazos = []   # (cruce, sentido 'entra'/'sale', rumbo, arista)
    geo_angle = {}
    from geo import km as kmb
    for name, c in cruces.items():
        if c is None:
            continue
        p = kmb([c["lat"]], [c["lng"]])[0]
        dist = np.hypot(*(G0.xy - p).T)
        core = set(np.where(dist <= RADIO)[0]) or {int(dist.argmin())}
        for e in range(len(G0.r)):
            i, j = int(G0.r[e]), int(G0.c[e])
            for far, sentido, ok in ((i, "entra", j in core and i not in core), (j, "sale", i in core and j not in core)):
                if ok:
                    dx, dy = G0.xy[far] - p; ang = (np.degrees(np.arctan2(dx, dy)) + 360) % 360
                    lab = rumbo(dx, dy); brazos.append((name, sentido, f"{lab}@{far}", (i, j)))
                    geo_angle[(name, f"{lab}@{far}")] = ang
    edges = sorted({b[3] for b in brazos})
    eidx = {e: k for k, e in enumerate(edges)}
    pred = {}
    for mname, (kind, mult, th) in MODELOS.items():
        cost = G.net(mult)[2]
        f = flujos_sp(G, cost, nodes, T, edges) if kind == "sp" else flujos_pi(G, cost, th, nodes, T, edges)
        pred[mname] = f
        print("flujos listos:", mname, flush=True)

    # Enmienda 1: etiquetas nominales de Miovision -> giro común por cruce, solo con geometría y etiquetas
    ANG = {k: 45 * i for i, k in enumerate(SECT)}
    remap = {}
    for name in sorted({b[0] for b in brazos}):
        labs = sorted(set(obs[obs.intersection == name].entrance) | set(obs[obs.intersection == name].exit))
        arms = sorted({b[2] for b in brazos if b[0] == name})
        geo_ang = {a: geo_angle[(name, a)] for a in arms}
        def cost(r):
            return sum(min(abs(((g - ANG[l] - r) + 180) % 360 - 180) for l in labs) for g in geo_ang.values())
        r = min(range(-44, 45), key=cost)
        for a, g in geo_ang.items():
            remap[(name, a)] = min(labs, key=lambda l: abs(((g - ANG[l] - r) + 180) % 360 - 180))
    brazos = [(b[0], b[1], remap[(b[0], b[2])], b[3]) for b in brazos]
    tot = {name: max(sum(pred[m][eidx[b[3]]] for b in brazos if b[0] == name) for m in MODELOS)
           for name in {b[0] for b in brazos}}
    excl = sorted(n for n, v in tot.items() if v < 50)
    print("excluidos (sin demanda Bluebikes):", excl)
    brazos = [b for b in brazos if b[0] not in excl]
    rows = []
    for name in sorted({b[0] for b in brazos}):
        for sentido, col in (("entra", "entrance"), ("sale", "exit")):
            o = obs[obs.intersection == name].groupby(col).n.sum()
            sect = sorted(set(o.index) | {b[2] for b in brazos if b[0] == name and b[1] == sentido})
            for s in sect:
                r = {"cruce": name, "sentido": sentido, "rumbo": s, "observado": float(o.get(s, 0.0))}
                for mname in MODELOS:
                    r[mname] = float(sum(pred[mname][eidx[b[3]]] for b in brazos if b[0] == name and b[1] == sentido and b[2] == s))
                rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTD, "r7_turns_arms.csv"), index=False)

    # repartos dentro de cada cruce y sentido
    res = {"enmienda": 1, "excluidos": excl, "cruces": int(df.cruce.nunique()), "brazos": int(len(df)), "modelos": {}}
    g = df.groupby(["cruce", "sentido"])
    err = {m: [] for m in MODELOS}; wts = []; keys = []
    for k, d in g:
        so = d.observado / max(d.observado.sum(), 1e-9)
        wts.append(d.observado.sum()); keys.append(k[0])
        for m in MODELOS:
            sm = d[m] / d[m].sum() if d[m].sum() > 0 else d[m] * 0 + 1 / len(d)
            err[m].append(float(np.abs(so - sm).sum() / 2))   # fracción de tráfico mal repartida
    wts = np.array(wts); keys = np.array(keys)
    for m in MODELOS:
        e = np.array(err[m])
        res["modelos"][m] = {"error_reparto_ponderado": float(np.average(e, weights=wts)),
                             "spearman_volumen": float(spearmanr(df.observado, df[m]).statistic)}
    rng = np.random.default_rng(0); cr = np.unique(keys)
    boot = {}
    for a, b in [("Integral de caminos", "Camino más corto"),
                 ("Integral de caminos + tipo de vía", "Camino más corto + tipo de vía"),
                 ("Camino más corto + tipo de vía", "Camino más corto"),
                 ("Integral de caminos + tipo de vía", "Integral de caminos"),
                 ("PI theta_R Boston (16)", "Camino más corto"), ("PI theta_R Concepcion (8)", "Camino más corto"), ("PI theta_R Boston (16)", "Integral de caminos")]:
        d = np.array(err[b]) - np.array(err[a])     # positivo = a reparte mejor
        bs = []
        for _ in range(1000):
            pick = rng.choice(cr, len(cr))
            ix = np.concatenate([np.where(keys == c)[0] for c in pick])
            bs.append(np.average(d[ix], weights=wts[ix]))
        boot[f"{a} mejor que {b}"] = {"reduccion_error": float(np.average(d, weights=wts)),
                                     "IC95": [float(x) for x in np.percentile(bs, [2.5, 97.5])]}
    res["bootstrap"] = boot
    json.dump(res, open(os.path.join(OUTD, "r7_turns.json"), "w"), ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
