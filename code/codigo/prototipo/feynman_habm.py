"""
feynman_habm.py
===============

Prototype: Feynman path integrals for an urban h-ABM on H3.

What it computes
----------------
1. The propagator Z = (I - W)^-1 on an H3 mesh, with
       W = P_ref · diag(exp(-c / lambda))
   where P_ref is the reference transition matrix (your "free propagator")
   and c(h) the local cost of entering cell h according to the agent's Lagrangian.
   It is the Randomized Shortest Paths / Bag-of-Paths formulation
   (Saerens et al. 2009; Kivimäki et al. 2014; Françoisse et al. 2017),
   equivalent to recursive logit (Fosgerau et al. 2013).

2. The free energy between cells, F(a, b) = -lambda · log Z_h(a, b), with
   Z_h(a, b) = Z(a, b) / Z(b, b) (paths that end on arrival at b).

3. The expected flow per cell on a trip a -> b (passage probability),
   the agent's local policy and the sampling of trajectories.

4. The decision by free energy: P(accept) = 1 / (1 + exp(ΔF / lambda)),
   with ΔF = F_with_event - F_without_event, and the LLM as modulator of the
   social coupling beta.

Dependencies: numpy, scipy, matplotlib (for the demo) and optionally h3>=4.
If `h3` is not installed, a hexagonal substitute with the same API is used,
enough to test the method (it does not reproduce the real H3 indices).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import splu

# ---------------------------------------------------------------------------
# H3 (real or substitute)
# ---------------------------------------------------------------------------
try:  # h3 >= 4
    import h3 as _h3

    _h3.latlng_to_cell  # v4 API check
    H3_REAL = True
except Exception:  # pragma: no cover - used when h3 is not available
    H3_REAL = False


class _HexShim:
    """Axial hexagonal mesh with the minimal h3 v4 API used by this module.

    Only for testing without the h3 library. Size approximate to H3 (edge in m).
    """

    _EDGE_M = {7: 1406.0, 8: 531.0, 9: 201.0, 10: 76.0}

    def __init__(self):
        self._ref: Optional[Tuple[float, float]] = None

    def _size_deg(self, res: int, lat: float) -> Tuple[float, float]:
        edge = self._EDGE_M.get(res, 201.0)
        dlat = edge / 111_320.0
        dlng = edge / (111_320.0 * math.cos(math.radians(lat)))
        return dlat, dlng

    @staticmethod
    def _parse(cell: str) -> Tuple[int, int, int]:
        _, res, q, r = cell.split("_")
        return int(res), int(q), int(r)

    def latlng_to_cell(self, lat: float, lng: float, res: int) -> str:
        if self._ref is None:
            self._ref = (lat, lng)
        lat0, lng0 = self._ref
        dlat, dlng = self._size_deg(res, lat0)
        x = (lng - lng0) / dlng
        y = (lat - lat0) / dlat
        q = (math.sqrt(3) / 3 * x - y / 3)
        r = (2 / 3 * y)
        # cube rounding
        cx, cz = q, r
        cy = -cx - cz
        rx, ry, rz = round(cx), round(cy), round(cz)
        dx, dy, dz = abs(rx - cx), abs(ry - cy), abs(rz - cz)
        if dx > dy and dx > dz:
            rx = -ry - rz
        elif dy > dz:
            ry = -rx - rz
        else:
            rz = -rx - ry
        return f"hex_{res}_{int(rx)}_{int(rz)}"

    def cell_to_latlng(self, cell: str) -> Tuple[float, float]:
        res, q, r = self._parse(cell)
        lat0, lng0 = self._ref
        dlat, dlng = self._size_deg(res, lat0)
        x = math.sqrt(3) * (q + r / 2)
        y = 1.5 * r
        return lat0 + y * dlat, lng0 + x * dlng

    def grid_disk(self, cell: str, k: int) -> List[str]:
        res, q, r = self._parse(cell)
        out = []
        for dq in range(-k, k + 1):
            for dr in range(max(-k, -dq - k), min(k, -dq + k) + 1):
                out.append(f"hex_{res}_{q + dq}_{r + dr}")
        return out

    def cell_to_boundary(self, cell: str) -> List[Tuple[float, float]]:
        res, _, _ = self._parse(cell)
        lat, lng = self.cell_to_latlng(cell)
        dlat, dlng = self._size_deg(res, self._ref[0])
        pts = []
        for i in range(6):
            ang = math.radians(60 * i + 30)
            pts.append((lat + math.sin(ang) * dlat, lng + math.cos(ang) * dlng))
        return pts


h3 = _h3 if H3_REAL else _HexShim()


# ---------------------------------------------------------------------------
# City: H3 mesh + thematic layers
# ---------------------------------------------------------------------------
class CityGrid:
    """H3 mesh of an area with adjacency and thematic layers normalized to [0, 1]."""

    def __init__(self, cells: Iterable[str]):
        self.cells: List[str] = sorted(set(cells))
        self.idx: Dict[str, int] = {c: i for i, c in enumerate(self.cells)}
        self.n = len(self.cells)
        latlng = np.array([h3.cell_to_latlng(c) for c in self.cells])
        self.lat, self.lng = latlng[:, 0], latlng[:, 1]

        rows, cols = [], []
        for c in self.cells:
            i = self.idx[c]
            for nb in h3.grid_disk(c, 1):
                j = self.idx.get(nb)
                if j is not None and j != i:
                    rows.append(i)
                    cols.append(j)
        self.adj = sp.csr_matrix(
            (np.ones(len(rows)), (rows, cols)), shape=(self.n, self.n)
        )
        self.layers: Dict[str, np.ndarray] = {}

    @classmethod
    def from_center(cls, lat: float, lng: float, res: int = 9, k: int = 12):
        c0 = h3.latlng_to_cell(lat, lng, res)
        return cls(h3.grid_disk(c0, k))

    def cell_at(self, lat: float, lng: float, res: int = 9) -> int:
        """Index of the mesh cell closest to (lat, lng)."""
        c = h3.latlng_to_cell(lat, lng, res)
        if c in self.idx:
            return self.idx[c]
        d = (self.lat - lat) ** 2 + (self.lng - lng) ** 2
        return int(np.argmin(d))

    # -- layers -------------------------------------------------------------
    def add_layer(self, name: str, values: Dict[str, float] | np.ndarray):
        """Adds a layer. Accepts a dict {h3_cell: value} or an array aligned with self.cells.
        It is normalized to [0, 1]."""
        if isinstance(values, dict):
            v = np.array([values.get(c, 0.0) for c in self.cells], dtype=float)
        else:
            v = np.asarray(values, dtype=float)
        lo, hi = v.min(), v.max()
        self.layers[name] = (v - lo) / (hi - lo) if hi > lo else np.zeros_like(v)

    def phi(self, names: Sequence[str]) -> np.ndarray:
        """Matrix (n_cells, n_layers) with the requested features."""
        return np.column_stack([self.layers[k] for k in names])

    # -- free propagator ----------------------------------------------------
    def reference_random_walk(self) -> sp.csr_matrix:
        """Default P_ref: uniform random walk between H3 neighbors."""
        deg = np.asarray(self.adj.sum(axis=1)).ravel()
        return sp.diags(1.0 / deg) @ self.adj

    def reference_from_traces(
        self, traces: Iterable[Sequence[str]], smoothing: float = 0.5
    ) -> sp.csr_matrix:
        """P_ref from observed trajectories (sequences of H3 cells).

        If your route matrix is origin-destination (probability of each route between
        pairs of points), traverse those routes as weighted traces: count the
        transitions between consecutive cells and normalize by rows. The
        smoothing mixes in the random walk so that no neighbor is left at zero.
        """
        rows, cols, vals = [], [], []
        for tr in traces:
            ids = [self.idx[c] for c in tr if c in self.idx]
            for a, b in zip(ids[:-1], ids[1:]):
                if a != b:
                    rows.append(a)
                    cols.append(b)
                    vals.append(1.0)
        counts = sp.csr_matrix((vals, (rows, cols)), shape=(self.n, self.n))
        counts = counts.multiply(self.adj > 0)  # neighbors only
        counts = counts + smoothing * self.adj
        deg = np.asarray(counts.sum(axis=1)).ravel()
        return sp.csr_matrix(sp.diags(1.0 / deg) @ counts)


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------
@dataclass
class Agent:
    """Humanized agent.

    weights: layer -> weight. Positive = attracts it, negative = avoids it.
    lam: bounded rationality (lambda). Small = optimizer; large = explorer.
    beta: social belonging with other agents (0-1).
    wishes: layer -> intensity of the wish (potential wells).
    """

    name: str
    weights: Dict[str, float]
    lam: float = 0.5
    beta: Dict[str, float] = field(default_factory=dict)
    wishes: Dict[str, float] = field(default_factory=dict)
    base_cost: float = 1.0  # cost per step (time/effort), c0 > 0
    time_pressure: float = 1.0  # multiplies the opportunity cost (tight schedule > 1)


# ---------------------------------------------------------------------------
# Path integral for an agent
# ---------------------------------------------------------------------------
class PathIntegral:
    """Feynman propagator (imaginary time) of an agent on the mesh."""

    def __init__(self, city: CityGrid, agent: Agent, P_ref: Optional[sp.csr_matrix] = None):
        self.city, self.agent = city, agent
        self.P_ref = P_ref if P_ref is not None else city.reference_random_walk()
        self.cost = self.local_cost()
        self.lam = agent.lam
        boltz = np.exp(-self.cost / self.lam)
        self.W = sp.csr_matrix(self.P_ref @ sp.diags(boltz))
        self.I = sp.identity(city.n, format="csc")
        self._lu = splu((self.I - self.W).tocsc())
        self._zcol: Dict[int, np.ndarray] = {}

    # -- Lagrangian -----------------------------------------------------------
    def local_cost(self) -> np.ndarray:
        """Local cost of entering each cell.

        c(h) = c0 + Σ_k |w_k| · (1 - φ_k(h))  if w_k > 0  (penalizes the lack of what it likes)
                     + |w_k| · φ_k(h)         if w_k < 0  (penalizes what it avoids)
        It is -w·φ(h) plus a constant, but always >= c0 > 0, which guarantees
        that the series Σ W^n converges (spectral radius < 1).
        """
        a = self.agent
        c = np.full(self.city.n, a.base_cost)
        for k, w in a.weights.items():
            f = self.city.layers[k]
            c += abs(w) * ((1.0 - f) if w > 0 else f)
        return c

    # -- propagator ------------------------------------------------------------
    def Z_col(self, b: int) -> np.ndarray:
        """Column Z[:, b] = sum over all paths that arrive at b."""
        if b not in self._zcol:
            e = np.zeros(self.city.n)
            e[b] = 1.0
            self._zcol[b] = self._lu.solve(e)
        return self._zcol[b]

    def Z_hit(self, a: int, b: int) -> float:
        """Partition function of paths a -> b that end on arrival at b."""
        z = self.Z_col(b)
        return z[a] / z[b]

    def free_energy(self, a: int, b: int) -> float:
        """F(a, b) = -lambda · log Z_h(a, b). With lambda -> 0 it tends to the minimum cost."""
        if a == b:
            return 0.0
        return -self.lam * math.log(self.Z_hit(a, b))

    def free_energy_map(self, b: int) -> np.ndarray:
        """F(h, b) for all cells h (free-energy distance to the destination)."""
        z = self.Z_col(b)
        F = -self.lam * np.log(z / z[b])
        F[b] = 0.0
        return F

    # -- flow and policy --------------------------------------------------------
    def _absorbing(self, b: int):
        Wb = self.W.tolil(copy=True)
        Wb.rows[b] = []
        Wb.data[b] = []
        Wb = Wb.tocsr()
        lu = splu((self.I - Wb).tocsc())
        return Wb, lu

    def flow(self, a: int, b: int) -> np.ndarray:
        """Expected number of visits to each cell on a trip a -> b.

        n(h) = Z(a, h) · Z(h, b) / Z(a, b), with b absorbing. It is the
        'passage probability' given by the path integral.
        """
        _, lu = self._absorbing(b)
        ea = np.zeros(self.city.n); ea[a] = 1.0
        eb = np.zeros(self.city.n); eb[b] = 1.0
        z_from = lu.solve(ea, trans="T")  # Z[a, :]
        z_to = lu.solve(eb)                # Z[:, b]
        return z_from * z_to / z_to[a]

    def sample_paths(self, a: int, b: int, n_paths: int = 20, max_len: int = 400,
                     rng: Optional[np.random.Generator] = None) -> List[List[int]]:
        """Samples trajectories with the exact policy of the path integral:
        π(h -> h') = W(h, h') · Z(h', b) / Z(h, b)."""
        rng = rng or np.random.default_rng(0)
        Wb, lu = self._absorbing(b)
        eb = np.zeros(self.city.n); eb[b] = 1.0
        z = lu.solve(eb)
        paths = []
        for _ in range(n_paths):
            h, path = a, [a]
            while h != b and len(path) < max_len:
                row = Wb.getrow(h)
                p = row.data * z[row.indices]
                p = p / p.sum()
                h = int(rng.choice(row.indices, p=p))
                path.append(h)
            paths.append(path)
        return paths

    def classical_path(self, a: int, b: int) -> List[int]:
        """Limit lambda -> 0: path of least action (Dijkstra on the local cost)."""
        G = sp.csr_matrix(self.city.adj @ sp.diags(self.cost))
        _, pred = dijkstra(G, indices=a, return_predecessors=True)
        path, h = [b], b
        while h != a and pred[h] >= 0:
            h = pred[h]
            path.append(h)
        return path[::-1]


# ---------------------------------------------------------------------------
# Conversation features (LLM as action modulator)
# ---------------------------------------------------------------------------
LLM_PROMPT = (
    "Analiza esta conversación entre dos agentes urbanos. Devuelve solo JSON con "
    "valores entre 0 y 1: {\"persuasion\": ..., \"enthusiasm\": ..., \"trust\": ...}.\n\n"
    "Conversación:\n{transcript}"
)


def conversation_features(transcript: str, llm: Optional[Callable[[str], str]] = None) -> Dict[str, float]:
    """Extracts conversation features that modulate beta.

    llm: optional function prompt -> text (your LLM client). If not passed,
    a keyword heuristic is used so the flow can be tested.
    The LLM does not decide: it only changes the landscape of the action.
    """
    if llm is not None:
        raw = llm(LLM_PROMPT.format(transcript=transcript))
        data = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
        return {k: float(np.clip(data.get(k, 0.0), 0, 1)) for k in ("persuasion", "enthusiasm", "trust")}

    t = transcript.lower()
    pos = sum(t.count(w) for w in ("genial", "vamos", "te va a encantar", "porfa", "increíble", "seguro"))
    ent = sum(t.count(w) for w in ("!", "me encanta", "qué bien"))
    return {
        "persuasion": float(min(1.0, 0.2 + 0.2 * pos)),
        "enthusiasm": float(min(1.0, 0.1 + 0.15 * ent)),
        "trust": 0.5,
    }


# ---------------------------------------------------------------------------
# Decision by free energy
# ---------------------------------------------------------------------------
@dataclass
class Proposal:
    """Event proposed by one agent to another."""

    proposer: str
    event_cell: int
    duration_cost: float = 2.0     # opportunity cost of the event's time
    social_gain: float = 4.0       # maximum social value of attending with someone (beta = 1)
    place_gain: float = 3.0        # maximum value of the place according to preferences
    wish_gain: float = 2.0         # value of satisfying a wish present at the place
    kappa: float = 1.0             # sensitivity of beta to the LLM's persuasion
    place_layers: Tuple[str, ...] = ("vibrancy", "comercio")  # the event's own attributes


@dataclass
class Decision:
    agent: str
    p_accept: float
    delta_F: float
    terms: Dict[str, float]


def decide(pi: PathIntegral, home: int, next_activity: int, proposal: Proposal,
           conv: Optional[Dict[str, float]] = None) -> Decision:
    """The agent's decision on a proposal, comparing two sets of histories.

    F_without = F(home -> next activity)
    F_with = F(home -> event) + F(event -> next activity) + opportunity cost
            - social benefit - place value - satisfied wish
    P(accept) = 1 / (1 + exp((F_with - F_without) / lambda))
    """
    a, city = pi.agent, pi.city
    conv = conv or {"persuasion": 0.0, "enthusiasm": 0.0, "trust": 0.5}
    e = proposal.event_cell

    beta0 = a.beta.get(proposal.proposer, 0.0)
    beta_eff = min(1.0, beta0 * (1.0 + proposal.kappa * conv["persuasion"]) + 0.1 * conv["enthusiasm"])

    # value of the place: how much the agent likes the event's attributes
    place = sum(max(a.weights.get(k, 0.0), 0.0) * city.layers[k][e] for k in proposal.place_layers)
    place = min(1.0, place)
    wish = sum(v * city.layers[k][e] for k, v in a.wishes.items())

    F_sin = pi.free_energy(home, next_activity)
    F_go = pi.free_energy(home, e)
    F_back = pi.free_energy(e, next_activity)
    terms = {
        "desvío (energía libre)": F_go + F_back - F_sin,
        "coste de oportunidad": proposal.duration_cost * a.time_pressure,
        "beneficio social": -proposal.social_gain * beta_eff,
        "valor del lugar": -proposal.place_gain * place,
        "deseo satisfecho": -proposal.wish_gain * wish,
    }
    dF = sum(terms.values())
    p = 1.0 / (1.0 + math.exp(np.clip(dF / pi.lam, -50, 50)))
    return Decision(a.name, p, dF, terms)
