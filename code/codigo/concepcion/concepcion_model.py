"""
concepcion_model.py — Validation with floating-population data from Gran Concepción.

Question: does the path-integral accessibility (free energy F over the network
of H3 hexagons, with the Biobío river crossable only by bridges) explain better than the
alternatives WHO visits each place at midday?

Prediction (destination-constrained spatial interaction model):
  visitors to d coming from o  ∝  O_o · exp(-β · C(o, d)),  o ≠ d
  composition of visitors to d     =  mean of the residential composition of the origins,
                                      weighted by those flows
  predicted total composition of d =    e_d · residentes_d + (1 - e_d) · visitantes_d
with e_d the observed endogenous share. It is compared with the observed composition.

Competing impedances C(o, d):
  - no distance (β = 0)
  - Euclidean distance (ignores the river)
  - shortest path through the network (crosses the river only by bridges)
  - free energy F_θ = -(1/θ) log Z_h (path integral; all paths and bridges)

Validation: leave one commune out (11 folds). The parameters (β, θ) are fitted with
10 communes and evaluated on the remaining one.

Scenario: add the Puente Industrial (Hualpén–San Pedro, opened in September 2025)
and predict the change in visitor composition and accessibility per commune. Since these
data predate the opening, it is a prediction that can be tested against a later version
of the dataset.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, dijkstra, minimum_spanning_tree
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from georef import build

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("PF_CSV", "/mnt/user-data/uploads/poblacion_flotante_V2025_01_R08_normal__1_.csv")

GC = ["CONCEPCIÓN", "TALCAHUANO", "HUALPÉN", "SAN PEDRO DE LA PAZ", "CHIGUAYANTE", "PENCO",
      "TOMÉ", "CORONEL", "LOTA", "HUALQUI", "SANTA JUANA"]
SOUTH = {"SAN PEDRO DE LA PAZ", "CORONEL", "LOTA", "SANTA JUANA"}
GSE = ["gse_ab", "gse_c1a", "gse_c1b", "gse_c2", "gse_c3", "gse_d", "gse_e"]
WEEKDAYS = [2, 3, 4, 5, 6]
MIDDAY = [11, 12, 13, 14, 15, 16]
HOME_HOURS = [7, 22]


# ---------------------------------------------------------------------------
# 1. Data: residents, residential composition, midday target
# ---------------------------------------------------------------------------
def load():
    df, hx, diag = build(DATA)
    g = hx[hx.comuna.isin(GC) & (hx.base == 89)].reset_index(drop=True)
    d = df[df.h3_9.isin(g.h3_9) & df.id_dia_semana.isin(WEEKDAYS)].copy()

    # residents at home (7 and 22 h): population × endogenous share
    h = d[d.hora.isin(HOME_HOURS)].copy()
    h["home"] = h.poblacion_flotante * h.proporcion_endogena
    O = h.groupby("h3_9").home.mean()
    # residential composition: composition at 7 and 22 h weighted by population at home
    rc = h.groupby("h3_9").apply(lambda x: pd.Series(np.average(x[GSE], axis=0, weights=x.home + 1e-9), index=GSE))

    m = d[d.hora.isin(MIDDAY)].copy()
    agg = m.groupby("h3_9").apply(lambda x: pd.Series({
        "pop": x.poblacion_flotante.mean(),
        "e": np.average(x.proporcion_endogena, weights=x.poblacion_flotante + 1e-9),
        **dict(zip(GSE, np.average(x[GSE], axis=0, weights=x.poblacion_flotante + 1e-9))),
    }))
    g["O"] = g.h3_9.map(O).fillna(0).values
    R = rc.reindex(g.h3_9).fillna(0).values
    R = R / np.maximum(R.sum(1, keepdims=True), 1e-9)
    T = agg.reindex(g.h3_9)
    obs = T[GSE].fillna(0).values
    obs = obs / np.maximum(obs.sum(1, keepdims=True), 1e-9)
    g["pop13"] = T["pop"].fillna(0).values
    g["e13"] = T["e"].fillna(1).values
    return g, R, obs, diag


# ---------------------------------------------------------------------------
# 2. Network: neighboring hexagons + links between clusters on the same bank + bridges
# ---------------------------------------------------------------------------
def _nearest_pair(P, ia, ib):
    d, j = cKDTree(P[ib]).query(P[ia])
    k = int(np.argmin(d))
    return ia[k], ib[j[k]], d[k]


def build_network(g, industrial=False):
    P = g[["x", "y"]].values
    n = len(g)
    pairs = cKDTree(P).query_pairs(1.01, output_type="ndarray")
    rows, cols, lens = list(pairs[:, 0]), list(pairs[:, 1]), [1.0] * len(pairs)

    # road links between clusters on the same bank (minimum spanning tree per component)
    A = sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    nc, lab = connected_components(A, directed=False)
    bank = np.array([g.comuna.values[lab == c].tolist() for c in range(nc)], dtype=object)
    comp_bank = np.array([("S" if pd.Series(b).isin(SOUTH).mean() > 0.5 else "N") for b in bank])
    G = np.full((nc, nc), np.inf)
    best = {}
    for a in range(nc):
        for b in range(a + 1, nc):
            if comp_bank[a] != comp_bank[b]:
                continue
            i, j, dist = _nearest_pair(P, np.where(lab == a)[0], np.where(lab == b)[0])
            G[a, b] = dist
            best[(a, b)] = (i, j, dist)
    mst = minimum_spanning_tree(sp.csr_matrix(np.where(np.isfinite(G), G, 0))).tocoo()
    links = []
    for a, b in zip(mst.row, mst.col):
        i, j, dist = best[(min(a, b), max(a, b))]
        rows.append(i); cols.append(j); lens.append(dist)
        links.append(("vial", g.comuna[i], g.comuna[j], round(float(dist), 2)))

    # existing Concepción–San Pedro bridges: 4 crossings spread along the closest stretch
    sp_i = np.where(g.comuna == "SAN PEDRO DE LA PAZ")[0]
    cc_i = np.where(g.comuna == "CONCEPCIÓN")[0]
    d, j = cKDTree(P[cc_i]).query(P[sp_i])
    near = d < d.min() + 3.0
    cand = np.column_stack([sp_i[near], cc_i[j[near]], d[near]])
    mid = (P[cand[:, 0].astype(int)] + P[cand[:, 1].astype(int)]) / 2
    axis = np.linalg.svd(mid - mid.mean(0))[2][0]
    s = (mid - mid.mean(0)) @ axis
    for q in (0.125, 0.375, 0.625, 0.875):
        k = int(np.argmin(np.abs(s - np.quantile(s, q)) + 0.01 * cand[:, 2]))
        i, jj, dist = int(cand[k, 0]), int(cand[k, 1]), float(cand[k, 2])
        rows.append(i); cols.append(jj); lens.append(dist)
        links.append(("puente existente", "SAN PEDRO DE LA PAZ", "CONCEPCIÓN", round(dist, 2)))

    if industrial:
        i, jj, dist = _nearest_pair(P, np.where(g.comuna == "HUALPÉN")[0], sp_i)
        rows.append(i); cols.append(jj); lens.append(float(dist))
        links.append(("Puente Industrial", "HUALPÉN", "SAN PEDRO DE LA PAZ", round(float(dist), 2)))

    r = np.array(rows + cols); c = np.array(cols + rows); L = np.array(lens + lens)
    return r, c, L, links


# ---------------------------------------------------------------------------
# 3. Impedances
# ---------------------------------------------------------------------------
def euclid(g):
    P = g[["x", "y"]].values
    return np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))


def shortest(g, net):
    r, c, L, _ = net
    M = sp.csr_matrix((L, (r, c)), shape=(len(g), len(g)))
    return dijkstra(M, directed=False)


def free_energy(g, net, theta):
    """F_θ(o, d) = -(1/θ) log Z_h(o, d), Z = (I - W)^-1, W = P_ref ∘ exp(-θ·length)."""
    r, c, L, _ = net
    n = len(g)
    deg = np.bincount(r, minlength=n)
    w = (1.0 / deg[r]) * np.exp(-theta * L)
    W = sp.csr_matrix((w, (r, c)), shape=(n, n))
    lu = splu((sp.identity(n, format="csc") - W).tocsc())
    Z = lu.solve(np.eye(n))
    Zh = Z / np.diag(Z)[None, :]
    with np.errstate(divide="ignore"):
        F = -np.log(np.maximum(Zh, 1e-300)) / theta
    np.fill_diagonal(F, 0.0)
    return F


# ---------------------------------------------------------------------------
# 4. Prediction and error
# ---------------------------------------------------------------------------
def predict(C, beta, g, R):
    K = np.exp(-beta * (C - np.nanmin(C[np.isfinite(C)])))
    K[~np.isfinite(C)] = 0.0
    np.fill_diagonal(K, 0.0)
    flows = K * g.O.values[:, None]                 # o -> d
    vis = flows.T @ R / np.maximum(flows.sum(0)[:, None], 1e-12)
    e = g.e13.values[:, None]
    return e * R + (1 - e) * vis, flows


def tvd_error(pred, obs, g, mask):
    w = (g.pop13 * (1 - g.e13)).values * mask
    tvd = 0.5 * np.abs(pred - obs).sum(1)
    return float(np.sum(w * tvd) / np.sum(w))


def loco_cv(name, Cs, g, R, obs, betas):
    """Cs: dict parameter -> impedance matrix. Returns the mean test error and the error per commune."""
    preds = {(p, b): predict(C, b, g, R)[0] for p, C in Cs.items() for b in betas}
    res = {}
    for com in GC:
        test = (g.comuna == com).values.astype(float)
        train = 1 - test
        best = min(preds, key=lambda k: tvd_error(preds[k], obs, g, train))
        res[com] = {"param": best, "error": tvd_error(preds[best], obs, g, test)}
    w = np.array([(g.pop13 * (1 - g.e13))[g.comuna == c].sum() for c in GC])
    mean = float(np.average([res[c]["error"] for c in GC], weights=w))
    full = min(preds, key=lambda k: tvd_error(preds[k], obs, g, np.ones(len(g))))
    return mean, res, full


def main():
    g, R, obs, diag = load()
    km = diag["escala"]
    print(f"Hexágonos Gran Concepción: {len(g)} · km por unidad: {km:.3f}")
    net0 = build_network(g, industrial=False)
    for l in net0[3]:
        print("  enlace:", l)

    betas = np.round(np.concatenate([[0.0], np.geomspace(0.02, 2.0, 18)]), 4)
    E = euclid(g)
    S = shortest(g, net0)
    thetas = [0.25, 0.5, 1.0, 2.0]
    Fs = {th: free_energy(g, net0, th) for th in thetas}

    results = {}
    for name, Cs in [("Sin distancia", {"-": E}), ("Euclídea", {"-": E}), ("Camino más corto (red)", {"-": S}),
                     ("Energía libre (integral de caminos)", Fs)]:
        b = [0.0] if name == "Sin distancia" else betas[1:]
        mean, per, full = loco_cv(name, Cs, g, R, obs, b)
        results[name] = {"error_prueba": mean, "por_comuna": {c: round(v["error"], 4) for c, v in per.items()},
                         "parametros_todo": {"theta": full[0], "beta": float(full[1])}}
        print(f"{name:40s} error de prueba (TVD medio ponderado): {mean:.4f} · parámetros {full}")

    # --- Puente Industrial scenario with the best free-energy model ----------------------
    th, beta = results["Energía libre (integral de caminos)"]["parametros_todo"]["theta"], \
        results["Energía libre (integral de caminos)"]["parametros_todo"]["beta"]
    net1 = build_network(g, industrial=True)
    F0, F1 = Fs[th], free_energy(g, net1, th)
    S1 = shortest(g, net1)
    p0, fl0 = predict(F0, beta, g, R)
    p1, fl1 = predict(F1, beta, g, R)
    bs = results["Camino más corto (red)"]["parametros_todo"]["beta"]
    q0, _ = predict(S, bs, g, R)
    q1, _ = predict(S1, bs, g, R)

    # logsum accessibility per origin: A_o = log Σ_d D_d exp(-β F)
    D = (g.pop13 * (1 - g.e13)).values

    def access(C, b):
        K = np.exp(-b * (C - np.nanmin(C[np.isfinite(C)])))
        np.fill_diagonal(K, 0.0)
        return np.log(K @ D + 1e-300)
    a0, a1 = access(F0, beta), access(F1, beta)
    sc = np.array([7, 6, 5, 4, 3, 2, 1])                      # socioeconomic index (AB=7 … E=1)
    rows = []
    for com in GC:
        m = (g.comuna == com).values
        wv = (g.pop13 * (1 - g.e13)).values[m]
        rows.append({
            "comuna": com,
            "cambio_accesibilidad_logsum": float(np.average((a1 - a0)[m], weights=g.O.values[m] + 1e-9)),
            "cambio_indice_GSE_visitantes_integral": float(np.average(((p1 - p0)[m] @ sc), weights=wv + 1e-9)),
            "cambio_indice_GSE_visitantes_camino_corto": float(np.average(((q1 - q0)[m] @ sc), weights=wv + 1e-9)),
            "flujo_visitantes_desde_otra_orilla_antes": float(_cross_share(fl0, g, m)),
            "flujo_visitantes_desde_otra_orilla_despues": float(_cross_share(fl1, g, m)),
        })
    scen = pd.DataFrame(rows).sort_values("cambio_accesibilidad_logsum", ascending=False)
    print("\nPredicción registrada — Puente Industrial (antes → después):")
    print(scen.round(4).to_string(index=False))
    results["escenario_puente_industrial"] = scen.round(5).to_dict(orient="records")
    results["enlaces_red"] = [list(l) for l in net1[3]]
    results["km_por_unidad"] = km
    with open(os.path.join(HERE, "resultados_concepcion.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=str)
    np.savez_compressed(os.path.join(HERE, "estado.npz"), a0=a0, a1=a1, p0=p0, p1=p1, obs=obs,
                        x=g.x.values, y=g.y.values, lat=g.lat.values, lng=g.lng.values)
    g.to_csv(os.path.join(HERE, "hexagonos_gc.csv"), index=False)
    return results


def _cross_share(flows, g, mask_dest):
    south = g.comuna.isin(SOUTH).values
    f = flows[:, mask_dest]
    dest_south = south[mask_dest]
    cross = f[south][:, ~dest_south].sum() + f[~south][:, dest_south].sum()
    return cross / max(f.sum(), 1e-12)


if __name__ == "__main__":
    main()
