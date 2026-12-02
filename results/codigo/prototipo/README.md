# Prototype: Feynman path integrals in h-ABM on H3

Accompanies the document *Feynman path integrals in an urban h-ABM: methodological proposal*.

## Files

| File | Contents |
| --- | --- |
| `feynman_habm.py` | Module: H3 mesh, layers, agent, propagator Z, free energy, flows, trajectories, decision |
| `demo_dos_agentes.py` | Demo with two agents (Lucía and Marco) and a proposal from Ana |
| `figuras/` | Layers, propagator flows and decision by free energy |
| `salida_demo.txt` | Console output of the demo |

## Installation and running

```bash
pip install numpy scipy matplotlib h3      # h3 >= 4
python demo_dos_agentes.py
```

Without `h3` installed, the module uses a substitute hexagonal mesh with the same API
(`latlng_to_cell`, `cell_to_latlng`, `grid_disk`, `cell_to_boundary`). That is how it was
run here. With the real `h3`, the cells are genuine H3 indices and the rest of the
code does not change.

## What it computes

1. **Propagator**: `W = P_ref · diag(exp(-c/λ))`, `Z = (I - W)^-1` (sparse LU factorization).
   `c(h)` is the local cost of the agent's Lagrangian: `c0 + Σ|w_k|·(1-φ_k)` for what attracts
   it and `|w_k|·φ_k` for what it avoids. It is always greater than 0, which guarantees convergence.
2. **Free energy**: `F(a,b) = -λ log Z_h(a,b)`, with `Z_h = Z(a,b)/Z(b,b)`.
3. **Flow**: expected visits per cell in a trip a → b (b absorbing), `n(h) = Z(a,h)·Z(h,b)/Z(a,b)`.
4. **Trajectories**: exact policy `π(h→h') = W(h,h')·Z(h',b)/Z(h,b)`.
5. **Decision**: `P(accept) = 1/(1+exp(ΔF/λ))`, with ΔF broken down into detour, opportunity cost,
   social benefit (β modulated by the conversation), place value and satisfied wish.

## Demo results

| Agent | λ | Visits in unsafe zone | ΔF | P(accept) |
| --- | --- | --- | --- | --- |
| Lucía (walker, Ana's friend, β = 0.8) | 0.6 | 0 % | −1.09 | 0.86 |
| Marco (commuter, time only, β = 0.2) | 0.15 | 21 % | +4.97 | 0.00 |

Numerical checks: the analytic visits match 4,000 sampled trajectories (maximum difference
0.009), and F converges to the cost of the minimum path when λ → 0 (after discounting the
`-λ log P_ref` term).

## How to connect your data

- **Layers**: `city = CityGrid(your_h3_cells)` and `city.add_layer("safety", {cell: value, ...})`.
- **Route matrix**: if it is a transition matrix between neighboring cells, pass it directly as
  `P_ref` (sparse, row-normalized). If they are origin-destination routes, convert them with
  `city.reference_from_traces(routes)`, which counts transitions between consecutive cells.
- **Agents**: the `weights`, `lam`, `beta`, `wishes` and `time_pressure` come from the embedding
  (profile, social network, schedule and wishes).
- **LLM**: `conversation_features(transcript, llm=your_function)`, where `your_function(prompt) -> str`
  returns the JSON `{persuasion, enthusiasm, trust}`. Without an LLM a keyword heuristic is used.
  The LLM does not decide: it only modulates β.

## Prototype limitations

- Synthetic layers and city; the parameters (gains, λ) are set by hand to illustrate, not
  calibrated. The planned calibration is MaxEnt IRL on real traces.
- A single H3 resolution; multi-resolution and self-consistent vibrancy are not implemented.
- `flow` and `sample_paths` refactor the matrix per destination. For whole cities it is advisable
  to cache by destination or group agents by archetype.
