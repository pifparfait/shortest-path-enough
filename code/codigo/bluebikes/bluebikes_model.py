"""
bluebikes_model.py — Does the path integral explain real trips better than the straight line
or the shortest path? Data: Bluebikes trips (Boston–Cambridge), Charles River as a barrier.

Network: 200 m hexagonal grid over Boston–Cambridge; the Charles River is only crossed by
bridges (approximate coordinates, geo.py). Each station is assigned to the nearest node.

Competing distances between stations o and d:
  - Euclidean: straight line (ignores the river)
  - Shortest path (SP): minimum length through the network
  - Path integral (RSP): with W = P_ref ∘ exp(-θ·longitud), Z = (I - W)^-1 y
      F_θ(o,d)   = -(1/θ) log Z_h(o,d)              (free energy, for destinations)
      E_θ[L](o,d) = -∂ log Z_h / ∂θ                  (expected route length, for times)

Tests (fit on one month, evaluate on another):
  A. Times: median duration per o-d pair (classic bike, subscribers) = a + b·distance.
  B. Destinations: P(d | o) ∝ A_d · exp(-β·C(o,d)); log-likelihood per trip in the test month
     with A_d and β fixed in the fit month; and share of trips that cross the river.
  C. Same as A and B, fitting with July 2024 and evaluating with August 2026.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from rsp_stable import log_zh_stable
from geo import BRIDGES, km, side_of_river

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
BOX = dict(lat=(42.335, 42.390), lng=(-71.150, -71.050))
SPACING = 0.2  # km


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_trips(month):
    cols = ["rideable_type", "started_at", "ended_at", "start_station_id", "end_station_id",
            "start_lat", "start_lng", "end_lat", "end_lng", "member_casual"]
    t = pd.read_csv(os.path.join(DATA, f"{month}-bluebikes-tripdata.csv"), usecols=cols)
    t = t.dropna(subset=["start_station_id", "end_station_id"])
    t["dur"] = (pd.to_datetime(t.ended_at) - pd.to_datetime(t.started_at)).dt.total_seconds() / 60
    t = t[(t.start_station_id != t.end_station_id) & t.dur.between(1, 60)]
    for p in ("start", "end"):
        t = t[t[f"{p}_lat"].between(*BOX["lat"]) & t[f"{p}_lng"].between(*BOX["lng"])]
    return t


def stations(*trip_sets):
    allt = pd.concat([pd.concat([x[["start_station_id", "start_lat", "start_lng"]].set_axis(["id", "lat", "lng"], axis=1),
                                 x[["end_station_id", "end_lat", "end_lng"]].set_axis(["id", "lat", "lng"], axis=1)])
                      for x in trip_sets])
    st = allt.groupby("id")[["lat", "lng"]].median()
    st["side"], st["d_river"] = side_of_river(st.lat, st.lng)
    return st


# ---------------------------------------------------------------------------
# Network with the river as a barrier
# ---------------------------------------------------------------------------
def build_lattice(bridges=BRIDGES):
    x0, y0 = km([BOX["lat"][0]], [BOX["lng"][0]])[0]
    x1, y1 = km([BOX["lat"][1]], [BOX["lng"][1]])[0]
    dy = SPACING * np.sqrt(3) / 2
    pts = []
    for r, y in enumerate(np.arange(y0, y1 + dy, dy)):
        for x in np.arange(x0 + (SPACING / 2 if r % 2 else 0), x1 + SPACING, SPACING):
            pts.append((x, y))
    P = np.array(pts)
    lat = 42.36 + P[:, 1] / 111.32
    lng = -71.09 + P[:, 0] / (111.32 * np.cos(np.radians(42.36)))
    side, _ = side_of_river(lat, lng)
    pairs = cKDTree(P).query_pairs(SPACING * 1.01, output_type="ndarray")
    keep = side[pairs[:, 0]] == side[pairs[:, 1]]
    pairs = pairs[keep]
    rows, cols, lens = list(pairs[:, 0]), list(pairs[:, 1]), [SPACING] * len(pairs)
    tree_n, tree_s = cKDTree(P[side > 0]), cKDTree(P[side < 0])
    idx_n, idx_s = np.where(side > 0)[0], np.where(side < 0)[0]
    for name, (la, ln) in bridges.items():
        b = km([la], [ln])[0]
        _, i = tree_n.query(b); _, j = tree_s.query(b)
        i, j = idx_n[i], idx_s[j]
        rows.append(i); cols.append(j); lens.append(float(np.linalg.norm(P[i] - P[j])))
    r = np.array(rows + cols); c = np.array(cols + rows); L = np.array(lens + lens)
    return P, side, (r, c, L)


def map_stations(st, P, side):
    S = km(st.lat, st.lng)
    node = np.empty(len(st), dtype=int)
    for s in (1, -1):
        m = st.side.values == s
        idx = np.where(side == s)[0]
        _, j = cKDTree(P[idx]).query(S[m])
        node[m] = idx[j]
    return node


# ---------------------------------------------------------------------------
# Distances
# ---------------------------------------------------------------------------
def dist_euclid(st):
    S = km(st.lat, st.lng)
    return np.sqrt(((S[:, None] - S[None]) ** 2).sum(-1))


def dist_sp(net, nodes, n):
    r, c, L = net
    M = sp.csr_matrix((L, (r, c)), shape=(n, n))
    D = dijkstra(M, directed=False, indices=np.unique(nodes))
    u = {v: k for k, v in enumerate(np.unique(nodes))}
    return D[[u[v] for v in nodes]][:, nodes]


def log_zh(net, nodes, n, theta):
    r, c, L = net
    return log_zh_stable(r, c, L, n, nodes, theta)


def rsp_quantities(net, nodes, n, theta, eps=1e-3):
    a = log_zh(net, nodes, n, theta)
    b = log_zh(net, nodes, n, theta + eps)
    F = -a / theta
    EL = -(b - a) / eps
    return F, EL


# ---------------------------------------------------------------------------
# Test A: travel times
# ---------------------------------------------------------------------------
def od_durations(t, sid):
    m = (t.rideable_type == "classic_bike") & (t.member_casual == "member")
    g = t[m].groupby(["start_station_id", "end_station_id"]).dur.agg(["median", "size"]).reset_index()
    g = g[g["size"] >= 5]
    g["o"] = g.start_station_id.map(sid); g["d"] = g.end_station_id.map(sid)
    return g.dropna(subset=["o", "d"]).astype({"o": int, "d": int})


def fit_line(x, y, w):
    X = np.column_stack([np.ones_like(x), x])
    beta = np.linalg.lstsq(X * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
    return beta


def eval_line(beta, x, y, w):
    pred = beta[0] + beta[1] * x
    res = y - pred
    r2 = 1 - np.sum(w * res ** 2) / np.sum(w * (y - np.average(y, weights=w)) ** 2)
    return {"R2": float(r2), "MAE_min": float(np.average(np.abs(res), weights=w))}


# ---------------------------------------------------------------------------
# Test B: destination choice
# ---------------------------------------------------------------------------
def od_counts(t, sid, ns):
    o = t.start_station_id.map(sid); d = t.end_station_id.map(sid)
    ok = o.notna() & d.notna()
    T = np.zeros((ns, ns))
    np.add.at(T, (o[ok].astype(int).values, d[ok].astype(int).values), 1)
    return T


def fit_dest(C, T, beta):
    K = np.exp(-beta * C); np.fill_diagonal(K, 0)
    Oi = T.sum(1); Dj = T.sum(0)
    A = Dj + 1e-9
    for _ in range(200):
        denom = K @ A
        pred = A * (K.T @ (Oi / np.maximum(denom, 1e-300)))
        A = A * np.where(pred > 0, Dj / np.maximum(pred, 1e-300), 1)
    return A


def loglik_dest(C, A, beta, T):
    K = np.exp(-beta * C); np.fill_diagonal(K, 0)
    P = K * A[None, :]
    P = P / np.maximum(P.sum(1, keepdims=True), 1e-300)
    m = T > 0
    return float(np.sum(T[m] * np.log(np.maximum(P[m], 1e-300))) / T.sum()), P


def cross_share_error(P, T, side):
    cross = side[:, None] != side[None, :]
    obs = (T * cross).sum(1) / np.maximum(T.sum(1), 1)
    pred = (P * cross).sum(1)
    w = T.sum(1)
    return float(np.average(np.abs(pred - obs), weights=w)), float(np.average(obs, weights=w)), float(np.average(pred, weights=w))


# ---------------------------------------------------------------------------
def run(train_month, test_month, label, thetas=(2.0, 4.0, 8.0, 16.0)):
    tr, te = load_trips(train_month), load_trips(test_month)
    st = stations(tr, te)
    common = sorted(set(tr.start_station_id) & set(te.start_station_id))
    st = st.loc[common]
    sid = {s: k for k, s in enumerate(st.index)}
    P, side_nodes, net = build_lattice()
    nodes = map_stations(st, P, side_nodes)
    n = len(P)
    side = st.side.values
    Dists = {"Euclídea": dist_euclid(st), "Camino más corto": dist_sp(net, nodes, n)}
    rsp = {th: rsp_quantities(net, nodes, n, th) for th in thetas}
    out = {"etiqueta": label, "estaciones": len(st), "nodos_red": n}

    # --- A. times
    a_tr, a_te = od_durations(tr, sid), od_durations(te, sid)
    resA = {}
    cands = {"Euclídea": {None: Dists["Euclídea"]}, "Camino más corto": {None: Dists["Camino más corto"]},
             "Integral de caminos (longitud esperada)": {th: rsp[th][1] for th in thetas}}
    for name, opts in cands.items():
        best = None
        for th, D in opts.items():
            x = D[a_tr.o, a_tr.d]; ok = np.isfinite(x)
            b = fit_line(x[ok], a_tr["median"].values[ok], a_tr["size"].values[ok])
            r = eval_line(b, x[ok], a_tr["median"].values[ok], a_tr["size"].values[ok])
            if best is None or r["R2"] > best[0]["R2"]:
                best = (r, th, b, D)
        _, th, b, D = best
        x = D[a_te.o, a_te.d]
        cross = side[a_te.o] != side[a_te.d]
        resA[name] = {"theta": th, "a_min": float(b[0]), "min_por_km": float(b[1]),
                      "todos": eval_line(b, x, a_te["median"].values, a_te["size"].values),
                      "cruzan_rio": eval_line(b, x[cross], a_te["median"].values[cross], a_te["size"].values[cross]),
                      "misma_orilla": eval_line(b, x[~cross], a_te["median"].values[~cross], a_te["size"].values[~cross]),
                      "pares_prueba": int(len(a_te)), "pares_cruzan": int(cross.sum())}
    out["A_tiempos"] = resA

    # --- B. destinations
    ns = len(st)
    Ttr, Tte = od_counts(tr, sid, ns), od_counts(te, sid, ns)
    betas = np.round(np.geomspace(0.05, 3.0, 22), 4)
    candB = {"Sin distancia": {None: np.zeros((ns, ns))}, "Euclídea": {None: Dists["Euclídea"]},
             "Camino más corto": {None: Dists["Camino más corto"]},
             "Integral de caminos (energía libre)": {th: rsp[th][0] for th in thetas}}
    resB = {}
    for name, opts in candB.items():
        best = None
        for th, C in opts.items():
            Cc = np.where(np.isfinite(C), C, 1e3)
            for b in ([0.0] if name == "Sin distancia" else betas):
                A = fit_dest(Cc, Ttr, b)
                ll, _ = loglik_dest(Cc, A, b, Ttr)
                if best is None or ll > best[0]:
                    best = (ll, th, b, A, Cc)
        ll_tr, th, b, A, Cc = best
        ll_te, Pte = loglik_dest(Cc, A, b, Tte)
        ce, obs_c, pred_c = cross_share_error(Pte, Tte, side)
        resB[name] = {"theta": th, "beta": float(b), "loglik_por_viaje_ajuste": ll_tr, "loglik_por_viaje_prueba": ll_te,
                      "error_cruce_rio_por_origen": ce, "cruce_observado": obs_c, "cruce_predicho": pred_c}
    out["B_destinos"] = resB
    out["viajes"] = {"ajuste": int(Ttr.sum()), "prueba": int(Tte.sum())}
    return out


if __name__ == "__main__":
    pairs = [("202607", "202608", "Julio 2026 → agosto 2026"), ("202407", "202608", "Julio 2024 → agosto 2026")]
    results = []
    for a, b, lab in pairs:
        r = run(a, b, lab)
        results.append(r)
        print(f"\n=== {lab}: {r['estaciones']} estaciones, {r['viajes']['ajuste']} / {r['viajes']['prueba']} viajes")
        print("A. Tiempos de viaje (R² y error medio en minutos, mes de prueba):")
        for k, v in r["A_tiempos"].items():
            print(f"  {k:42s} θ={v['theta']}  todos R²={v['todos']['R2']:.3f} MAE={v['todos']['MAE_min']:.2f} | "
                  f"cruzan río R²={v['cruzan_rio']['R2']:.3f} MAE={v['cruzan_rio']['MAE_min']:.2f} | "
                  f"misma orilla R²={v['misma_orilla']['R2']:.3f}")
        print("B. Destinos (log-verosimilitud por viaje en prueba; cruce del río):")
        for k, v in r["B_destinos"].items():
            print(f"  {k:42s} θ={v['theta']} β={v['beta']}  LL={v['loglik_por_viaje_prueba']:.4f}  "
                  f"cruce obs {v['cruce_observado']:.3f} pred {v['cruce_predicho']:.3f}  error/origen {v['error_cruce_rio_por_origen']:.3f}")
    with open(os.path.join(HERE, "resultados_bluebikes.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=str)
