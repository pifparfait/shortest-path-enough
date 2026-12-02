"""
demo_dos_agentes.py
===================

Prototype demo: two agents with different profiles, the same H3 city,
the same origin-destination and the same event proposal.

  - Lucía: walker, values green and safe areas, high lambda (explores),
           close friend of Ana (beta = 0.8).
  - Marco: commuter in a hurry, barely weighs the environment, low lambda
           (almost an optimizer), distant acquaintance of Ana (beta = 0.2).

Ana proposes that they have a drink at a café in a commercial, vibrant area, off
their route. For each of them it computes:
  1. the propagator Z and the expected flow of their route home -> next activity;
  2. the decision by free energy, with the conversation (LLM or heuristic)
     as modulator of the social coupling.

Run:  python demo_dos_agentes.py   -> writes PNGs to ./figuras
With your data: replace the synthetic layers with your H3 layers (city.add_layer
with a dict {cell: value}) and P_ref with city.reference_from_traces(your_routes).
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap

from feynman_habm import (H3_REAL, Agent, CityGrid, PathIntegral, Proposal,
                          conversation_features, decide, h3)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figuras")
os.makedirs(OUT, exist_ok=True)

# Palette (tokens from the visualization guide): blue = Lucía, orange = Marco
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SURFACE = "#fcfcfb"
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f3f7fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
)

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
})

# ---------------------------------------------------------------------------
# 1. Synthetic city on H3 (center: Puerta del Sol, Madrid)
# ---------------------------------------------------------------------------
LAT0, LNG0, RES = 40.4168, -3.7038, 9
city = CityGrid.from_center(LAT0, LNG0, res=RES, k=13)
print(f"H3 real: {H3_REAL} · celdas: {city.n}")

# local coordinates in km to generate smooth layers
x = (city.lng - LNG0) * 111.32 * np.cos(np.radians(LAT0))
y = (city.lat - LAT0) * 111.32


def bump(cx, cy, s):
    return np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s ** 2))


city.add_layer("verde", bump(-0.9, 0.3, 0.5) + 0.8 * bump(1.6, -0.6, 0.45) + 0.6 * bump(-0.2, -1.6, 0.5))
city.add_layer("seguridad", 1.0 - 0.9 * bump(0.25, -0.2, 0.5) - 0.4 * bump(1.5, 1.6, 0.4))
city.add_layer("vibrancy", bump(-0.5, 1.2, 0.6) + 0.7 * bump(0.0, 0.0, 0.8))
city.add_layer("comercio", bump(-0.55, 1.25, 0.35) + 0.5 * bump(0.9, -1.0, 0.4))

home = city.cell_at(LAT0 - 0.0120, LNG0 - 0.0175, RES)   # southwest
work = city.cell_at(LAT0 + 0.0100, LNG0 + 0.0180, RES)   # northeast (next activity)
cafe = city.cell_at(LAT0 + 0.0112, LNG0 - 0.0065, RES)   # café in the commercial area

# ---------------------------------------------------------------------------
# 2. Agents and propagators
# ---------------------------------------------------------------------------
lucia = Agent("Lucía", weights={"verde": 1.2, "seguridad": 1.6, "vibrancy": 0.6},
              lam=0.6, beta={"Ana": 0.8}, wishes={"comercio": 1.0})
marco = Agent("Marco", weights={},  # only time matters to them
              lam=0.15, beta={"Ana": 0.2}, time_pressure=1.5)

P_ref = city.reference_random_walk()  # your route matrix would go here
pis = {a.name: PathIntegral(city, a, P_ref) for a in (lucia, marco)}

# ---------------------------------------------------------------------------
# 3. Conversation and decision
# ---------------------------------------------------------------------------
dialogo = {
    "Lucía": "Ana: ¡Vamos al café nuevo, te va a encantar! Lucía: ¡Qué bien, me encanta esa zona!",
    "Marco": "Ana: Oye, ¿te vienes al café? Marco: Tengo algo después, ya veré.",
}
prop = Proposal(proposer="Ana", event_cell=cafe)

decisions = {}
for name, pi in pis.items():
    conv = conversation_features(dialogo[name])  # pass llm=your_client to use a real LLM
    d = decide(pi, home, work, prop, conv)
    decisions[name] = d
    print(f"\n{name}: P(acepta) = {d.p_accept:.2f} · ΔF = {d.delta_F:+.2f} · λ = {pi.lam}")
    print(f"  rasgos conversación: {conv}")
    for k, v in d.terms.items():
        print(f"  {k:<24} {v:+.2f}")
    cp = pi.classical_path(home, work)
    print(f"  F(casa→actividad) = {pi.free_energy(home, work):.2f} "
          f"(incluye -λ·log P_ref del camino); acción del camino clásico = "
          f"{sum(pi.cost[h] for h in cp[1:]):.2f} en {len(cp) - 1} pasos")

# ---------------------------------------------------------------------------
# 4. Figures
# ---------------------------------------------------------------------------
polys = [[(lng, lat) for lat, lng in h3.cell_to_boundary(c)] for c in city.cells]
LAYER_EN = {"verde": "green", "seguridad": "safety", "vibrancy": "vibrancy", "comercio": "commerce"}
TERM_EN = {"desvío (energía libre)": "detour (free energy)", "coste de oportunidad": "opportunity cost",
           "beneficio social": "social benefit", "valor del lugar": "place value", "deseo satisfecho": "wish fulfilled"}


def hexmap(ax, values, vmax=None, cmap=SEQ):
    pc = PolyCollection(polys, array=values, cmap=cmap, edgecolors=SURFACE, linewidths=0.4)
    pc.set_clim(0, vmax if vmax is not None else values.max())
    ax.add_collection(pc)
    ax.set_xlim(city.lng.min() - 0.002, city.lng.max() + 0.002)
    ax.set_ylim(city.lat.min() - 0.002, city.lat.max() + 0.002)
    ax.set_aspect(1 / np.cos(np.radians(LAT0)))
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    return pc


def markers(ax, event=True):
    pts = [(home, "Home", "o"), (work, "Activity", "s")] + ([(cafe, "Café (event)", "D")] if event else [])
    for h, label, m in pts:
        left = label.startswith("Café")
        ax.plot(city.lng[h], city.lat[h], m, ms=9, mfc="white", mec=INK, mew=1.5, zorder=5)
        ax.annotate(label, (city.lng[h], city.lat[h]), xytext=(-8 if left else 8, 8),
                    textcoords="offset points", ha="right" if left else "left",
                    fontsize=9, color=INK, zorder=6,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))


# Figure 1: thematic layers (potential φ)
fig, axes = plt.subplots(1, 4, figsize=(16, 4.6))
for ax, name in zip(axes, ["verde", "seguridad", "vibrancy", "comercio"]):
    hexmap(ax, city.layers[name], vmax=1)
    markers(ax)
    ax.set_title(f"Layer “{LAYER_EN[name]}”", loc="left", fontsize=11, color=INK)
fig.suptitle("Thematic layers on H3: the potential φ(h) that bends the paths (0 = low, 1 = high)",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "1_capas.png"), dpi=150)
plt.close(fig)

# Figure 2: expected flow (passage probability) + sampled trajectories
flows = {name: pi.flow(home, work) for name, pi in pis.items()}
inseguro = city.layers["seguridad"] < 0.5
share = {name: n[inseguro].sum() / n.sum() for name, n in flows.items()}
print("\nFracción de visitas en celdas inseguras (seguridad < 0.5):",
      {k: round(v, 3) for k, v in share.items()})
lng_lo, lng_hi = sorted([city.lng[home], city.lng[work]])
lat_lo, lat_hi = sorted([city.lat[home], city.lat[work]])
fig, axes = plt.subplots(1, 2, figsize=(14, 6.4))
for ax, (name, pi), col in zip(axes, pis.items(), (BLUE, ORANGE)):
    n = flows[name]
    pc = hexmap(ax, np.clip(n, 0, 1), vmax=1)
    for path in pi.sample_paths(home, work, n_paths=12, rng=np.random.default_rng(1)):
        ax.plot(city.lng[path], city.lat[path], color=col, lw=1.0, alpha=0.55, zorder=3)
    cp = pi.classical_path(home, work)
    ax.plot(city.lng[cp], city.lat[cp], color=INK, lw=2, ls="--", zorder=4, label="Classical path (λ → 0)")
    ax.plot([], [], color=col, lw=1.5, label="Sampled trajectories")
    ax.plot([], [], color=INK2, lw=0.9, ls=":", label="Unsafe cells (safety < 0.5)")
    ins = [c for c, bad in zip(polys, inseguro) if bad]
    ax.add_collection(PolyCollection(ins, facecolors="none", edgecolors=INK2, linewidths=0.9,
                                     linestyles=":", zorder=2))
    markers(ax, event=False)
    ax.set_xlim(lng_lo - 0.006, lng_hi + 0.006); ax.set_ylim(lat_lo - 0.005, lat_hi + 0.005)
    ax.set_title(f"{name} · λ = {pi.lam} · {share[name]:.0%} of visits in the unsafe area",
                 loc="left", fontsize=12, color=INK)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
cb = fig.colorbar(pc, ax=axes, shrink=0.7, pad=0.02)
cb.set_label("Expected visits per cell (clipped at 1)", color=INK2)
cb.outline.set_visible(False)
fig.suptitle("Same trip, two Lagrangians: Lucía avoids the unsafe spot; Marco spreads his flow over all minimal paths",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
fig.savefig(os.path.join(OUT, "2_propagador_flujos.png"), dpi=150, bbox_inches="tight")
plt.close(fig)

# Figure 3: decomposition of ΔF and sensitivity to persuasion
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.6), gridspec_kw={"width_ratios": [1.2, 1]})
terms = list(decisions["Lucía"].terms)
ypos = np.arange(len(terms))
h = 0.36
for off, (name, col) in zip((-h / 2 - 0.01, h / 2 + 0.01), (("Lucía", BLUE), ("Marco", ORANGE))):
    vals = [decisions[name].terms[t] for t in terms]
    ax1.barh(ypos + off, vals, height=h, color=col, label=name, edgecolor=SURFACE, linewidth=1)
    for yy, v in zip(ypos + off, vals):
        ax1.text(v + (0.08 if v >= 0 else -0.08), yy, f"{v:+.1f}", va="center",
                 ha="left" if v >= 0 else "right", fontsize=8.5, color=INK2)
ax1.axvline(0, color=INK2, lw=1)
ax1.set_yticks(ypos, [TERM_EN.get(t, t) for t in terms])
ax1.invert_yaxis()
ax1.grid(axis="x", color=GRID, lw=0.8)
ax1.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax1.spines[s].set_visible(False)
ax1.set_xlabel("Contribution to ΔF (positive = pushes towards declining)")
ax1.legend(frameon=False, loc="lower right")
subt = " · ".join(f"{n}: ΔF = {d.delta_F:+.1f}, P(accept) = {d.p_accept:.2f}" for n, d in decisions.items())
ax1.set_title(f"Decomposition of ΔF\n{subt}", loc="left", fontsize=11, color=INK)

dF = np.linspace(-6, 6, 241)
for name, col in (("Lucía", BLUE), ("Marco", ORANGE)):
    lam = pis[name].lam
    ps = 1.0 / (1.0 + np.exp(np.clip(dF / lam, -50, 50)))
    ax2.plot(dF, ps, color=col, lw=2)
    d = decisions[name]
    ax2.plot(d.delta_F, d.p_accept, "o", ms=9, mfc=col, mec=SURFACE, mew=2, zorder=5)
    ax2.annotate(f"{name} (λ = {lam})\nΔF = {d.delta_F:+.1f} → P = {d.p_accept:.2f}",
                 (d.delta_F, d.p_accept), xytext=(10, 14 if d.p_accept < 0.5 else -30),
                 textcoords="offset points", fontsize=9.5, color=INK)
ax2.axhline(0.5, color=INK2, lw=0.8, ls=":")
ax2.axvline(0, color=INK2, lw=0.8, ls=":")
ax2.set_ylim(-0.03, 1.03); ax2.set_xlim(-6, 6)
ax2.grid(color=GRID, lw=0.8); ax2.set_axisbelow(True)
for s in ("top", "right"):
    ax2.spines[s].set_visible(False)
ax2.set_xlabel("ΔF = F(with event) − F(without event)")
ax2.set_ylabel("P(accept)")
ax2.set_title("λ sets the slope: with low λ the decision is almost binary,\nwith high λ it is gradual", loc="left", fontsize=11, color=INK)
fig.suptitle("Free-energy decision: a replacement for the isConvinced? diamond",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "3_decision_energia_libre.png"), dpi=150)
plt.close(fig)

print(f"\nFiguras en {OUT}")
