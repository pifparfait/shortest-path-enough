"""
benchmark.py
============

Test bench: does the path integral add anything over the baselines?

Compares, on the same trajectories and out of sample:

  B0  Shortest path + rules: follows a minimum path (ties broken at random) with
      probability 1-ε of deviating at random. It is the classical ABM.
  M0  Path integral with cost per step only (1 parameter).
  M1  M0 + environment layers (safety, greenery).
  M2  M1 + heading term toward the destination (Bongiorno et al. 2021).

All parameters are estimated by maximum likelihood with the training
trajectories (in M0-M2 it is MaxEnt IRL / recursive logit). λ is absorbed into
the scale of β, so F is expressed in "equivalent steps" by dividing by β0.

Data
----
By default, a "synthetic reality" generated with a process DIFFERENT from all the
models: myopic walkers (without global planning), heterogeneous (each
person has their own weights), that do not backtrack (memory,
non-Markovian) and that orient themselves by Euclidean distance and heading to the
destination. No candidate model is the true process.

To use real data: `load_traces(...)` must return a list of
(archetype, [consecutive cell indices]) and replace `synthetic_reality`.

Metrics
-------
1. Mean log-likelihood per step and next-step accuracy, on two
   test sets: destinations seen in training and new destinations.
2. Correlation between expected visits per cell and observed visits.
3. Error in the fraction of visits to unsafe zones.
4. Parameter recovery (identifiability) with data from the model itself.
5. Logsum accessibility under an intervention (improving the safety of a zone).
6. Computation time.

The "LLM that decides directly" baseline requires an LLM: see
`llm_decision_baseline`, which measures the variability between runs.

Run: python benchmark.py   (writes figuras/4_benchmark.png and resultados_benchmark.json)
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize, minimize_scalar
from scipy.sparse.csgraph import shortest_path
from scipy.sparse.linalg import splu

from feynman_habm import CityGrid

HERE = os.path.dirname(os.path.abspath(__file__))
RNG_SEED = 7


# ---------------------------------------------------------------------------
# 1. City and edge geometry
# ---------------------------------------------------------------------------
@dataclass
class Graph:
    city: CityGrid
    xy: np.ndarray          # (n, 2) local coordinates in km
    rows: np.ndarray        # aristas (h -> h')
    cols: np.ndarray
    edge_id: Dict[Tuple[int, int], int]
    dirs: np.ndarray        # (E, 2) unit direction of each edge
    pref: np.ndarray        # P_ref per edge (uniform random walk)
    hops: np.ndarray        # (n, n) distance in steps
    n: int


def build_graph(k: int = 11) -> Graph:
    lat0, lng0 = 40.4168, -3.7038
    city = CityGrid.from_center(lat0, lng0, res=9, k=k)
    x = (city.lng - lng0) * 111.32 * np.cos(np.radians(lat0))
    y = (city.lat - lat0) * 111.32
    xy = np.column_stack([x, y])

    def bump(cx, cy, s):
        return np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s ** 2))

    city.add_layer("seguridad", 1.0 - 0.9 * bump(0.2, -0.1, 0.45) - 0.6 * bump(-1.1, 1.0, 0.35))
    city.add_layer("verde", bump(-0.8, 0.4, 0.45) + 0.8 * bump(1.2, -0.7, 0.4) + 0.6 * bump(0.3, 1.3, 0.35))

    A = city.adj.tocoo()
    rows, cols = A.row.astype(int), A.col.astype(int)
    d = xy[cols] - xy[rows]
    dirs = d / np.linalg.norm(d, axis=1, keepdims=True)
    deg = np.bincount(rows, minlength=city.n)
    pref = 1.0 / deg[rows]
    edge_id = {(int(a), int(b)): e for e, (a, b) in enumerate(zip(rows, cols))}
    hops = shortest_path(city.adj, unweighted=True)
    return Graph(city, xy, rows, cols, edge_id, dirs, pref, hops, city.n)


def heading_cost(g: Graph, b: int) -> np.ndarray:
    """Angular deviation of each edge with respect to the direction to the destination, in [0, 1]."""
    to_goal = g.xy[b] - g.xy[g.rows]
    norm = np.linalg.norm(to_goal, axis=1)
    cos = np.where(norm > 0, (g.dirs * to_goal).sum(1) / np.maximum(norm, 1e-12), 1.0)
    return (1.0 - cos) / 2.0


# ---------------------------------------------------------------------------
# 2. Synthetic reality (a process different from all the models)
# ---------------------------------------------------------------------------
ARCHETYPES = {
    # safety     green  heading progress temperature
    "paseante": dict(a_s=2.2, a_g=1.6, a_h=1.0, a_d=5.0, tau=0.9),
    "commuter": dict(a_s=0.2, a_g=0.1, a_h=2.0, a_d=9.0, tau=0.6),
}


def synthetic_reality(g: Graph, n_trips: int, dests: Sequence[int], rng: np.random.Generator,
                      max_len: int = 120) -> List[Tuple[str, int, List[int]]]:
    """Myopic, heterogeneous walkers without backtracking. Returns (archetype, destination, path)."""
    seg, verde = g.city.layers["seguridad"], g.city.layers["verde"]
    out = []
    nbrs = [g.cols[g.rows == h] for h in range(g.n)]
    while len(out) < n_trips:
        arch = rng.choice(list(ARCHETYPES))
        p = {k: v * (rng.lognormal(0, 0.35) if k != "tau" else 1.0) for k, v in ARCHETYPES[arch].items()}
        b = int(rng.choice(dests))
        cand = np.where((g.hops[:, b] >= 8) & (g.hops[:, b] <= 16))[0]
        a = int(rng.choice(cand))
        path, prev, h = [a], -1, a
        while h != b and len(path) < max_len:
            nb = nbrs[h]
            nb = nb[nb != prev] if len(nb) > 1 else nb
            goal = g.xy[b] - g.xy[h]
            step = g.xy[nb] - g.xy[h]
            cos = (step @ goal) / (np.linalg.norm(step, axis=1) * max(np.linalg.norm(goal), 1e-9))
            prog = np.linalg.norm(g.xy[b] - g.xy[nb], axis=1) - np.linalg.norm(goal)
            cost = (1.0 + p["a_s"] * (1 - seg[nb]) + p["a_g"] * (1 - verde[nb])
                    + p["a_h"] * (1 - cos) / 2 + p["a_d"] * prog)
            u = -cost / p["tau"] + rng.gumbel(size=len(nb))
            prev, h = h, int(nb[np.argmax(u)])
            path.append(h)
        if h == b:
            out.append((str(arch), b, path))
    return out


def load_traces(g: Graph, records) -> List[Tuple[str, int, List[int]]]:
    """Converts real traces to the test bench format.

    records: iterable of (archetype, [h3_cell, h3_cell, ...]) with consecutive cells.
    Repeated consecutive cells are collapsed; jumps between non-neighboring cells are
    discarded (it is advisable to interpolate first with h3.grid_path_cells). The destination is the
    last cell. It replaces synthetic_reality in main().
    """
    out = []
    for arch, cells in records:
        ids = [g.city.idx[c] for c in cells if c in g.city.idx]
        ids = [h for i, h in enumerate(ids) if i == 0 or h != ids[i - 1]]
        if len(ids) < 2 or any((a, b) not in g.edge_id for a, b in zip(ids[:-1], ids[1:])):
            continue
        out.append((str(arch), ids[-1], ids))
    return out


# ---------------------------------------------------------------------------
# 3. Models: all are expressed as a policy π_b(h -> h') per destination
# ---------------------------------------------------------------------------
class PathIntegralModel:
    """Path integral with cost per edge c_e = β0 + βs(1-safety) + βg(1-green) + βh·heading.

    β = exp(θ) > 0 guarantees the convergence of Z. λ is absorbed into the scale of β.
    """

    FEATURES = {"M0": [], "M1": ["seguridad", "verde"], "M2": ["seguridad", "verde", "rumbo"]}

    def __init__(self, g: Graph, name: str):
        self.g, self.name = g, name
        self.feats = self.FEATURES[name]
        self.theta = np.zeros(1 + len(self.feats))
        self.layers = dict(g.city.layers)

    def n_params(self) -> int:
        return len(self.theta)

    def edge_cost(self, b: int, theta: Optional[np.ndarray] = None) -> np.ndarray:
        beta = np.exp(self.theta if theta is None else theta)
        c = np.full(len(self.g.rows), beta[0])
        for k, f in enumerate(self.feats, start=1):
            if f == "rumbo":
                c += beta[k] * heading_cost(self.g, b)
            else:
                c += beta[k] * (1.0 - self.layers[f][self.g.cols])
        return c

    def _W_z(self, b: int, theta=None):
        """Returns log w per edge and log z per cell (z = Z[:, b], absorbing destination).

        First tries the sparse linear solution; if z falls below the range of
        floating point (high costs), solves the soft Bellman equation in
        log space: log z(h) = logsumexp_h' [log w(h,h') + log z(h')], log z(b) = 0.
        """
        g = self.g
        logw = np.log(g.pref) - self.edge_cost(b, theta)
        logw[g.rows == b] = -np.inf  # absorbing destination
        w = np.exp(logw)
        W = sp.csr_matrix((w, (g.rows, g.cols)), shape=(g.n, g.n))
        eb = np.zeros(g.n); eb[b] = 1.0
        z = splu((sp.identity(g.n, format="csc") - W).tocsc()).solve(eb)
        if np.all(np.isfinite(z)) and z.min() > 1e-250:
            return logw, np.log(z)
        return logw, self._log_z_iter(logw, b)

    def _log_z_iter(self, logw, b, tol=1e-10, max_iter=20000):
        g = self.g
        v = np.full(g.n, -np.inf); v[b] = 0.0
        for _ in range(max_iter):
            m = logw + v[g.cols]
            mx = np.full(g.n, -np.inf)
            np.maximum.at(mx, g.rows, m)
            s = np.zeros(g.n)
            ok = np.isfinite(mx[g.rows])
            np.add.at(s, g.rows[ok], np.exp(m[ok] - mx[g.rows][ok]))
            new = np.where(s > 0, mx + np.log(np.where(s > 0, s, 1.0)), -np.inf)
            new[b] = 0.0
            if np.all(np.isfinite(new)) and np.max(np.abs(new - v)) < tol:
                return new
            v = new
        return v

    def policy(self, b: int) -> sp.csr_matrix:
        g = self.g
        logw, logz = self._W_z(b)
        lp = logw + logz[g.cols] - np.where(g.rows == b, 0.0, logz[g.rows])
        p = np.where(np.isfinite(lp), np.exp(lp), 0.0)
        return sp.csr_matrix((p, (g.rows, g.cols)), shape=(g.n, g.n))

    def loglik(self, steps_by_dest, theta=None) -> float:
        ll = 0.0
        for b, (h, h2, e) in steps_by_dest.items():
            logw, logz = self._W_z(b, theta)
            ll += np.sum(logw[e] + logz[h2] - logz[h])
        return ll if np.isfinite(ll) else -1e12

    def fit(self, steps_by_dest):
        f = lambda t: -self.loglik(steps_by_dest, t)
        best = None
        for start in (np.zeros(len(self.theta)), np.full(len(self.theta), -1.0)):
            res = minimize(f, start, method="L-BFGS-B", bounds=[(-7, 3)] * len(self.theta))
            if best is None or res.fun < best.fun:
                best = res
        self.theta = best.x
        self.se_theta = self._std_errors(f, best.x)
        return self

    @staticmethod
    def _std_errors(f, x, h=1e-3):
        """Standard errors from the inverse of the numerical Hessian of -log L (in θ = log β)."""
        k = len(x)
        H = np.zeros((k, k))
        for i in range(k):
            for j in range(i, k):
                ei, ej = np.eye(k)[i] * h, np.eye(k)[j] * h
                H[i, j] = H[j, i] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * h * h)
        try:
            return np.sqrt(np.clip(np.diag(np.linalg.inv(H)), 0, None))
        except np.linalg.LinAlgError:
            return np.full(k, np.nan)

    def free_energy(self, a: int, b: int) -> float:
        """Logsum accessibility F(a, b) = -log Z_h(a, b), in the model's cost units."""
        _, logz = self._W_z(b)
        return -(logz[a] - logz[b])

    def params(self) -> Dict[str, float]:
        return dict(zip(["paso"] + self.feats, np.round(np.exp(self.theta), 3).tolist()))

    def params_ci(self) -> Dict[str, List[float]]:
        """95 % confidence intervals for β (from θ ± 1.96 SE)."""
        lo, hi = np.exp(self.theta - 1.96 * self.se_theta), np.exp(self.theta + 1.96 * self.se_theta)
        return {k: [round(float(a), 3), round(float(b), 3)] for k, a, b in zip(["paso"] + self.feats, lo, hi)}


class ShortestPathModel:
    """B0: shortest path by number of steps, ties broken at random, random deviation ε."""

    name = "B0"

    def __init__(self, g: Graph):
        self.g, self.eps = g, 0.1
        self.deg = np.bincount(g.rows, minlength=g.n)

    def n_params(self) -> int:
        return 1

    def _on_sp(self, b: int) -> np.ndarray:
        g = self.g
        on = g.hops[g.cols, b] == g.hops[g.rows, b] - 1
        k = np.bincount(g.rows, weights=on.astype(float), minlength=g.n)
        return on / np.maximum(k[g.rows], 1)

    def policy(self, b: int, eps: Optional[float] = None) -> sp.csr_matrix:
        g, e = self.g, self.eps if eps is None else eps
        p = (1 - e) * self._on_sp(b) + e / self.deg[g.rows]
        p[g.rows == b] = 0.0
        return sp.csr_matrix((p, (g.rows, g.cols)), shape=(g.n, g.n))

    def loglik(self, steps_by_dest, eps=None) -> float:
        g, e = self.g, self.eps if eps is None else eps
        ll = 0.0
        for b, (h, h2, idx) in steps_by_dest.items():
            p = (1 - e) * self._on_sp(b) + e / self.deg[g.rows]
            ll += np.sum(np.log(p[idx]))
        return ll

    def fit(self, steps_by_dest):
        r = minimize_scalar(lambda e: -self.loglik(steps_by_dest, e), bounds=(1e-4, 0.999), method="bounded")
        self.eps = r.x
        return self

    def params(self) -> Dict[str, float]:
        return {"epsilon": round(float(self.eps), 3)}


# ---------------------------------------------------------------------------
# 4. Evaluation utilities
# ---------------------------------------------------------------------------
def steps_by_destination(g: Graph, trips) -> Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    acc: Dict[int, List[Tuple[int, int, int]]] = {}
    for _, b, path in trips:
        for h, h2 in zip(path[:-1], path[1:]):
            acc.setdefault(b, []).append((h, h2, g.edge_id[(h, h2)]))
    return {b: tuple(np.array(v).T) for b, v in acc.items()}


def expected_visits(g: Graph, P: sp.csr_matrix, a: int, b: int) -> np.ndarray:
    """Expected visits per cell of a chain absorbing at b that starts at a."""
    Q = P.tolil(copy=True); Q.rows[b] = []; Q.data[b] = []
    ea = np.zeros(g.n); ea[a] = 1.0
    return splu((sp.identity(g.n, format="csc") - Q.tocsr()).tocsc()).solve(ea, trans="T")


def evaluate(g: Graph, model, trips) -> Dict[str, float]:
    sbd = steps_by_destination(g, trips)
    n_steps = sum(len(v[0]) for v in sbd.values())
    t0 = time.perf_counter()
    ll = model.loglik(sbd)
    hits = 0
    pred = np.zeros(g.n)
    obs = np.zeros(g.n)
    policies = {b: model.policy(b) for b in sbd}
    for _, b, path in trips:
        P = policies[b]
        for h, h2 in zip(path[:-1], path[1:]):
            row = P.getrow(h)
            hits += int(row.indices[np.argmax(row.data)] == h2)
        pred += expected_visits(g, P, path[0], b)
        np.add.at(obs, path, 1.0)
    secs = time.perf_counter() - t0
    unsafe = g.city.layers["seguridad"] < 0.5
    return {
        "loglik_por_paso": ll / n_steps,
        "acierto_siguiente_paso": hits / n_steps,
        "correlacion_flujos": float(np.corrcoef(pred, obs)[0, 1]),
        "zona_insegura_observada": float(obs[unsafe].sum() / obs.sum()),
        "zona_insegura_predicha": float(pred[unsafe].sum() / pred.sum()),
        "segundos": secs,
        "pasos": n_steps,
    }


# ---------------------------------------------------------------------------
# 5. LLM baseline (requires an LLM client; not run by default)
# ---------------------------------------------------------------------------
def llm_decision_baseline(llm: Callable[[str], str], prompt: str, n_runs: int = 20) -> Dict[str, float]:
    """Measures the stability of an LLM that directly decides whether to accept a proposal.

    llm: function prompt -> text. The prompt must describe agent, schedule and proposal
    and ask for a 'SI' (yes) or 'NO' answer. Returns the acceptance rate and its dispersion
    between runs. The decision by ΔF is deterministic: same input, same P(accept).
    """
    votes = [1.0 if llm(prompt).strip().upper().startswith("S") else 0.0 for _ in range(n_runs)]
    p = float(np.mean(votes))
    return {"tasa_aceptacion": p, "desviacion_entre_ejecuciones": float(np.sqrt(p * (1 - p))), "ejecuciones": n_runs}


# ---------------------------------------------------------------------------
# 6. Main experiment
# ---------------------------------------------------------------------------
def main():
    rng = np.random.default_rng(RNG_SEED)
    g = build_graph()
    print(f"Celdas: {g.n} · aristas: {len(g.rows)}")

    all_dests = rng.choice(g.n, size=30, replace=False)
    seen, unseen = all_dests[:20], all_dests[20:]
    data = synthetic_reality(g, 700, seen, rng)
    test_new = synthetic_reality(g, 200, unseen, rng)
    idx = rng.permutation(len(data))
    train = [data[i] for i in idx[:500]]
    test_seen = [data[i] for i in idx[500:]]

    results = {"arquetipos": {}, "recuperacion": {}, "accesibilidad": {}}
    fitted: Dict[str, Dict[str, object]] = {}
    for arch in ARCHETYPES:
        tr = [t for t in train if t[0] == arch]
        ts = [t for t in test_seen if t[0] == arch]
        tn = [t for t in test_new if t[0] == arch]
        sbd = steps_by_destination(g, tr)
        res_arch = {}
        fitted[arch] = {}
        for model in (ShortestPathModel(g), PathIntegralModel(g, "M0"),
                      PathIntegralModel(g, "M1"), PathIntegralModel(g, "M2")):
            t0 = time.perf_counter()
            model.fit(sbd)
            fit_s = time.perf_counter() - t0
            ll_train = model.loglik(sbd)
            n_train = sum(len(v[0]) for v in sbd.values())
            r = {
                "parametros": model.params(),
                "ic95": model.params_ci() if hasattr(model, "params_ci") else None,
                "n_parametros": model.n_params(),
                "aic_entrenamiento": float(2 * model.n_params() - 2 * ll_train),
                "segundos_ajuste": fit_s,
                "pasos_entrenamiento": n_train,
                "prueba_destinos_vistos": evaluate(g, model, ts),
                "prueba_destinos_nuevos": evaluate(g, model, tn),
            }
            res_arch[model.name] = r
            fitted[arch][model.name] = model
            print(f"{arch:9s} {model.name}: LL/paso vistos {r['prueba_destinos_vistos']['loglik_por_paso']:.3f} "
                  f"nuevos {r['prueba_destinos_nuevos']['loglik_por_paso']:.3f} · "
                  f"r flujos {r['prueba_destinos_nuevos']['correlacion_flujos']:.3f} · {model.params()}")
        results["arquetipos"][arch] = {"n_train": len(tr), "n_test_vistos": len(ts), "n_test_nuevos": len(tn),
                                       "modelos": res_arch}

    # --- Parameter recovery (identifiability) ---------------------
    true = PathIntegralModel(g, "M2")
    true.theta = np.log(np.array([0.8, 1.5, 0.7, 1.2]))
    sim = []
    pol = {}
    for _ in range(1000):
        b = int(rng.choice(seen))
        a = int(rng.choice(np.where((g.hops[:, b] >= 8) & (g.hops[:, b] <= 16))[0]))
        P = pol.setdefault(b, true.policy(b))
        h, path = a, [a]
        while h != b and len(path) < 200:
            row = P.getrow(h)
            h = int(rng.choice(row.indices, p=row.data / row.data.sum()))
            path.append(h)
        sim.append(("sim", b, path))
    est = PathIntegralModel(g, "M2").fit(steps_by_destination(g, sim))
    results["recuperacion"] = {"verdadero": true.params(), "estimado": est.params(),
                               "ic95": est.params_ci(), "trayectorias": len(sim)}
    print("Recuperación:", results["recuperacion"])

    # --- Logsum accessibility under an intervention --------------------------
    unsafe = g.city.layers["seguridad"] < 0.5
    pocket = unsafe & (np.linalg.norm(g.xy - np.array([0.2, -0.1]), axis=1) < 0.8)
    ods = [(t[2][0], t[1]) for t in test_new[:60]]
    for arch in ARCHETYPES:
        m = fitted[arch]["M2"]
        before = np.array([m.free_energy(a, b) for a, b in ods])
        m.layers["seguridad"] = np.where(pocket, 0.95, g.city.layers["seguridad"])
        after = np.array([m.free_energy(a, b) for a, b in ods])
        m.layers["seguridad"] = g.city.layers["seguridad"]
        gain = 100 * (before - after) / before
        results["accesibilidad"][arch] = {
            "F_antes": float(before.mean()),
            "F_despues": float(after.mean()),
            "mejora_media_pct": float(gain.mean()),
            "mejora_max_pct": float(gain.max()),
            "pares_con_mejora_1pct": int((gain > 1).sum()),
            "pares_od": len(ods),
        }
    hops_before = np.array([g.hops[a, b] for a, b in ods])
    results["accesibilidad"]["camino_mas_corto"] = {"mejora_media_pct": 0.0,
                                                     "distancia_media_pasos": float(hops_before.mean())}
    results["accesibilidad"]["celdas_intervenidas"] = int(pocket.sum())
    print("Accesibilidad:", json.dumps(results["accesibilidad"], ensure_ascii=False))

    with open(os.path.join(HERE, "resultados_benchmark.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    make_figure(g, results, fitted, test_new, pocket)


# ---------------------------------------------------------------------------
# 7. Figure
# ---------------------------------------------------------------------------
def make_figure(g, results, fitted, test_new, pocket):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, ORANGE, INK, INK2, GRID, SURFACE = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                         "figure.facecolor": SURFACE, "axes.facecolor": SURFACE})
    labels = {"B0": "B0 shortest\npath", "M0": "M0 time\nonly", "M1": "M1 +\nenvironment", "M2": "M2 +\nheading"}
    ARCH_EN = {"paseante": "Walker", "commuter": "Commuter"}
    models = ["B0", "M0", "M1", "M2"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4), gridspec_kw={"width_ratios": [1.3, 1.3, 1]})

    # Panel 1: log-likelihood improvement per step versus B0, new destinations
    ax = axes[0]
    pm = ["M0", "M1", "M2"]
    x = np.arange(len(pm)); w = 0.38
    for off, arch, col in ((-w / 2 - 0.01, "paseante", BLUE), (w / 2 + 0.01, "commuter", ORANGE)):
        mods = results["arquetipos"][arch]["modelos"]
        base = mods["B0"]["prueba_destinos_nuevos"]
        n_trips = results["arquetipos"][arch]["n_test_nuevos"]
        steps_per_trip = base["pasos"] / n_trips
        vals = [mods[m]["prueba_destinos_nuevos"]["loglik_por_paso"] - base["loglik_por_paso"] for m in pm]
        ax.bar(x + off, vals, width=w, color=col, label=f"{ARCH_EN[arch]} ({steps_per_trip:.0f} steps/trip)",
               edgecolor=SURFACE, linewidth=1)
        for xx, v in zip(x + off, vals):
            ax.text(xx, v + 0.003, f"+{v:.3f}\n×{math.exp(v * steps_per_trip):.1f}", ha="center", va="bottom",
                    fontsize=8.5, color=INK2)
    ax.set_xticks(x, [labels[m] for m in pm])
    ax.set_ylim(0, 0.2)
    ax.set_ylabel("Log-likelihood improvement per step versus B0")
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("Prediction with unseen destinations\n(×N = how many times more likely each observed trajectory is)",
                 loc="left", fontsize=11)

    # Panel 2: flows per cell, observed vs predicted (walkers, new destinations)
    ax = axes[1]
    tn = [t for t in test_new if t[0] == "paseante"]
    obs = np.zeros(g.n)
    for _, b, path in tn:
        np.add.at(obs, path, 1.0)
    for name, col, mk in (("B0", ORANGE, "o"), ("M2", BLUE, "o")):
        m = fitted["paseante"][name]
        pred = np.zeros(g.n)
        pols = {}
        for _, b, path in tn:
            P = pols.setdefault(b, m.policy(b))
            pred += expected_visits(g, P, path[0], b)
        r = results["arquetipos"]["paseante"]["modelos"][name]["prueba_destinos_nuevos"]["correlacion_flujos"]
        ax.scatter(obs, pred, s=14, color=col, alpha=0.55, label=f"{name}: r = {r:.2f}", edgecolors="none")
    lim = max(obs.max(), 1) * 1.05
    ax.plot([0, lim], [0, lim], color=INK2, lw=0.8, ls=":")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("Observed visits per cell"); ax.set_ylabel("Visits expected by the model")
    ax.grid(color=GRID); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("Flows per cell, walkers, new destinations", loc="left", fontsize=11)

    # Panel 3: logsum accessibility improvement from the intervention
    ax = axes[2]
    acc = results["accesibilidad"]
    names = ["Shortest path", "M2 walker", "M2 commuter"]
    vals = [0.0, acc["paseante"]["mejora_media_pct"], acc["commuter"]["mejora_media_pct"]]
    cols = [INK2, BLUE, ORANGE]
    ax.barh(names, vals, color=cols, height=0.5, edgecolor=SURFACE)
    for yy, v in enumerate(vals):
        ax.text(v + 0.05, yy, f"{v:.1f} %", va="center", fontsize=9, color=INK2)
    ax.invert_yaxis()
    ax.set_xlabel("Mean improvement in logsum accessibility (%)")
    ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title(f"Improving safety in {acc['celdas_intervenidas']} cells:\nthe shortest path does not notice",
                 loc="left", fontsize=11)

    fig.suptitle("Test bench: path integral versus shortest path (synthetic reality, out of sample)",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout()
    os.makedirs(os.path.join(HERE, "figuras"), exist_ok=True)
    fig.savefig(os.path.join(HERE, "figuras", "4_benchmark.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
