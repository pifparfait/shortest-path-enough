# Robustness checks after the review (M1, M2)

Code: `rsp_stable.py` (stable log Z), `robustness.py` (all runs), `figura_robust.py` (figure `robustness.png`).
Results: `res_robust_2026.json`, `res_robust_2024.json`; logs in `feynman/logs (not versioned)`.

```bash
python robustness.py data/osm.osm.gz 202607 202608 "July 2026 -> August 2026" res_robust_2026.json
python robustness.py data/osm.osm.gz 202407 202608 "July 2024 -> August 2026" res_robust_2024.json
python figura_robust.py
```

## 1. Stable F (M1)
`log_zh` no longer clamps Z at 1e-300 (it capped F at 690.8/θ, 10.8 km at θ = 64). It uses a per-destination
potential shift (exact; agrees with the old solve to 5e-13 where that was valid). The θ grid now goes to 256.
With the old clamp, 1.1 % of station pairs (0 % of test trips) were cut at θ = 64, and 36 % of pairs (6.7 % of trips) at θ = 128.
The stable fit-month profile has **no interior optimum**: it flattens at θ = 128–256, where F approaches the shortest path.

## 2. Shortest path with an intersection penalty (M2)
Rivals: Dijkstra on c + λ·log deg⁺(u) and on c + μ (constant cost per intersection); λ and μ chosen on the fit month.

## 3. Degree-2 chains merged
35 827 → 29 153 nodes (2026). Plain SP is unchanged (checked); PI changes.

## Result (gain in test log-likelihood per trip, 95 % CI over origin stations)
| Comparison | 2026 | 2024→2026 |
| --- | --- | --- |
| PI vs SP | +0.0028 [+0.0014, +0.0043] | −0.0004 [−0.0033, +0.0022] |
| PI + type vs SP + type | +0.0050 [+0.0031, +0.0072] | +0.0016 [+0.0007, +0.0024] |
| PI + type vs SP + log-degree + type | −0.0000 [−0.0000, +0.0000] | −0.0002 [−0.0003, −0.0001] |
| PI + type vs SP + per-intersection cost + type | −0.0001 [−0.0005, +0.0003] | −0.0018 [−0.0025, −0.0011] |
| Merged: PI + type vs SP + type | +0.0041 [+0.0025, +0.0059] | +0.0034 [+0.0018, +0.0051] |
| Merged: PI + type vs SP + log-degree + type | +0.0008 [−0.0004, +0.0021] | +0.0017 [−0.0002, +0.0038] |

The advantage over plain SP survives the stable F (smaller than before: +0.0050 vs +0.0058 in 2026), but it
**disappears against an SP with an intersection penalty**: the selected θ is 128–256, where PI is essentially the
zero-temperature SP with penalty λ ≈ log deg / θ. The gain comes from the per-intersection cost implied by
P_ref = 1/deg, not from path multiplicity. Travel-time R² is identical to SP (0.88 / 0.87).
Caveat: with chains merged the penalty is no longer per OSM node, so the merged PI stays above the penalised SP,
but with an interval that includes 0 (typed) in both periods.

## Timing (`timing.py`, `timing.json`; one process, 288 stations, 35 827 nodes, all station pairs, median of 2–3 runs)
| Model | Seconds |
| --- | --- |
| Euclidean | 0.001 |
| SP (Dijkstra) | 1.28 |
| SP + log-degree penalty | 1.16 |
| PI, one sparse solve (old, any θ) | 0.22–0.27 |
| PI stable, θ = 16 / 32 / 64 / 128 / 256 | 0.23 / 1.6 / 12.4 / 12.4 / 12.8 |

The cheap PI solve is only exact while θ·cost stays below ~690; the stable version needs one factorisation per destination
at large θ, so it is ~10× slower than SP there. SP with a penalty is as cheap as plain SP. LLM-based decisions were not timed.
