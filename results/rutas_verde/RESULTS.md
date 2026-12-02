# Green and blue detours on real GPS routes: results

Protocol: [PROTOCOL.md](PROTOCOL.md) (committed before any estimation). Code: `build.py`, `testA.py`, `testB.py`, `placebos.py`, `figures.py`. Raw numbers: `results/*.json`.

## En sencillo (veredicto)

**No encontramos evidencia de que la gente se desvíe de la ruta más corta para pasar junto a parques, ríos o costa.** En Boston–Cambridge en bici (1.163 viajes tipo desplazamiento) el efecto es cero, con o sin el corredor del Charles, y no supera a los placebos. En Gran Concepción en bici sale un efecto positivo (acepta ~50 m extra por cada 100 m de verde), pero una capa verde desplazada al azar produce algo parecido (percentil 81 de 200, umbral 95), así que no lo llamamos hallazgo. Caminando (33 rutas, 9 archivos) el efecto es grande y supera ambos placebos, pero con tan pocas rutas lo declaramos inconcluso desde el protocolo. La señal que aparece en Boston con agua y costa viene solo del Charles/Esplanade. Cautelas: ciclovías junto a ríos/parques, trazas públicas sesgadas a recreación, sin capa de árboles.

## Samples

| Run | Matched routes | Loops | Sinuous (>2x) | Commute-type with choice set | Files | Note |
|---|---|---|---|---|---|---|
| Boston bike | 1,298 | 59 | 76 | 1,163 (1,108 excl. Charles; 55 Charles-only) | 185 | |
| Concepción bike | 196 | 11 | 12 | 173 | 26 | recreation-like: 12 trips, not estimated |
| Concepción walk | 35 | 2 | 0 | 33 | 9 | |

Mean choice set ≈ 10–11 routes. Mean observed detour over shortest path: Boston 10.7%, Concepción bike 11.0%, walking 18.3%. Share of route within 50 m of green/water/coast: Boston 0.44 (observed) vs 0.44 (shortest path); Concepción bike 0.585 vs 0.567; walking 0.69 vs 0.63.

## Test A: conditional logit (exposure = km within 50 m of green ∪ water ∪ coast)

γ is utility per km of exposure (length coefficient ≈ −2.5 per km with controls). "Extra m" = metres of route accepted per additional 100 m of exposure = 100·γ/|b_len|. Main CIs: 95% percentile, **cluster bootstrap** (resampling GPX files, 2,000 replicates; γ and the length coefficient b_len are both re-estimated in every replicate and the ratio is computed per replicate). The tables below that were produced earlier with trip-level resampling are kept for comparison in `ci_trip` (results/testA.json). Shift-placebo percentile: share of 200 displaced-layer γ below the real γ (needs ≥ 95).

| Run / sample | γ no controls (M1) | γ with controls (M2) | Extra m per 100 m (M2) | ΔLL/trip M2 vs rival [CI] | Shift pct | Random-route pct |
|---|---|---|---|---|---|---|
| Boston, commute | 0.25 [−0.11, 0.66] | 0.03 [−0.54, 0.61] | 1 [−27, 23] | 0.000 [0.000, 0.003] | 45.5 | 61 |
| Boston, commute excl. Charles | 0.24 [−0.12, 0.64] | 0.05 [−0.61, 0.67] | 2 [−25, 24] | 0.000 [0.000, 0.004] | 43.5 | 60.5 |
| Boston, Charles corridor only (n=55) | 3.9 [0.1, 9.2] | 14.8 [8.8, 54] | 69 | 0.054 | – | – |
| Boston, sinuous (n=76) | −52 [−284, 437] | 16 [−29, 59] | not defined | 0.000 | – | – |
| Concepción bike, commute | 0.20 [−0.12, 0.70] | **0.96 [0.19, 1.98]** | 50 [8, 86] | 0.026 [0.001, 0.076] | **81** | 100 |
| Concepción walk (n=33, 9 files) | 3.9 [2.7, 7.9] | 8.7 [3.8, 21.3] | 95 [66, 124] | 0.57 [0.06, 0.96] | 99.5 | 100 |

By GPX-file bootstrap the CIs are wider (Boston M2 [−0.71, 0.82]; Concepción bike [0.13, 1.75]; walking [0.76, 39.8]). Cross-validated ΔLL/trip: Boston −0.0002, Concepción bike +0.042, walking +1.02 (implausibly large: small sample).

Sensitivity (M2, commute): radius 25 m / 100 m: Boston 0.58 [−0.06, 1.21] / −0.39 [−0.98, 0.28]; Concepción bike 0.76 [−0.15, 1.60] / 1.45 [0.55, 2.70]. Green only: Boston 0.13, Concepción 0.40 (both CIs include 0). Water+coast only: Boston all trips 1.96 [0.76, 3.03] (shift pct 91.5, z-pct 96) but 0.15 [−0.81, 1.59] without the Charles corridor, so the blue signal is the Charles; Concepción 0.41 (CI includes 0). The Charles-only and sinuous samples are not informative (almost every alternative is exposed there; the sinuous sample has 76 degenerate trips).

## Test B: detour when green is cheaply available (SP exposure share < 0.2)

Boston: 348 candidate trips, 60% have some gain within +10% length (mean gain 108 m). Detour regression slope (per km of available exposure gain, with controls): +10%: 0.165 [−0.06, 0.31], +20%: 0.067 [0.006, 0.153]. Take-up slope: +10%: 0.195 [0.02, 0.33], +20%: 0.068 [0.006, 0.145]. Placebos: length-bin permutation percentile ≈ 100, but **shifted-layer percentile is 94 (detour, +10%), 52 (detour, +20%), 47 and 17 (take-up)**: the take-up is mechanical (a route that wanders spatially covers more of whatever is nearby), so Test B does not beat the placebo. Concepción: 27 (bike) and 4 (walk) candidates, below the 30 minimum, not estimated. Exploratory (post hoc, A3): Concepción bike with threshold 0.35 / 0.5 gives 48 / 72 candidates and detour slopes 0.004 [−0.28, 0.11] / 0.025 [−0.05, 0.29]: nothing.

## Inference update: cluster vs trip-level CIs (point estimates and placebos unchanged)

Clusters = GPX trace files (a proxy for user; Boston file ids are per trace). Clusters per sample: Boston commute 185 (excl. Charles 179; Charles-only 31; sinuous 44), Concepción bike 26, Concepción walking 9. Metres per 100 m is `100·γ/|b_len|`, re-estimated jointly in each replicate (this was already so in the trip-level run; the narrow walking CI there came from γ and b_len moving together, not from ignoring b_len). b_len was negative in every replicate for all commute-type samples (0 replicates with b_len ≥ 0), so percentile CIs are valid; the sinuous sample (b_len > 0 in 1,928 of 2,000 replicates) has no defined ratio and is reported only in the appendix figure.

| Run / sample | γ M2 (point) | γ M2, trip CI | γ M2, cluster CI | m/100 m, trip CI | m/100 m, cluster CI | P(γ≤0), cluster |
|---|---|---|---|---|---|---|
| Boston commute (185 cl.) | 0.03 | [−0.54, 0.61] | [−0.72, 0.81] | [−27, 23] | [−39, 30] | 0.46 |
| Boston excl. Charles (179 cl.) | 0.05 | [−0.61, 0.67] | [−0.78, 0.88] | [−25, 24] | [−40, 32] | 0.44 |
| Boston Charles only (31 cl.) | 14.8 | [8.8, 54] | [7.4, 61] | [43, 115] | [29, 114] | 0.002 |
| Concepción bike (26 cl.) | 0.96 | [0.19, 1.98] | [0.03, 1.93] | [8, 86] | [1, 79] | 0.022 |
| Concepción walk (9 cl.) | 8.7 | [3.8, 21.3] | [1.0, 40.7] | [66, 124] | [24, 122] | 0.012 |

**What changes.** Boston: nothing; the null stays a precisely estimated null (cluster CI ± ~0.8 in γ, i.e. at most ~±35 m per 100 m). Concepción bike: the CI still excludes zero but only just (lower bound 0.03 in γ, 1 m per 100 m; 2.2% of replicates ≤ 0), so the positive sign is fragile on top of failing the shifted-layer placebo (percentile 81): still not a finding. Concepción walking: still excludes zero (γ 1.0 to 40.7), but the lower bound is much closer to zero and the interval is very wide; with 9 clusters percentile intervals are unreliable (leave-one-file-out γ 3.8 to 15.0), so it remains inconclusive by protocol. Test B slope CIs (`b_detour_CI`, `b_takeup_CI`) were already cluster (file) bootstraps and the regression SEs are cluster-robust, so they do not change. Sensitivity CIs (radii, green/blue) are now cluster-based in `fig_variants.png`; the text above that quotes trip-level CIs for them is superseded by `ci_cluster` in the JSON.

Test B for Concepción: 27 (bike) and 4 (walk) candidate trips, below the 30 minimum: not estimated (so `fig_testB.png` shows Boston only; the excl.-Charles panel was identical because no Charles trip is a candidate).

## Decision rule (PROTOCOL §5)

* Boston bike: fails (i), (ii), (iii). No evidence.
* Concepción bike: (i) yes, (iii) yes, (v) sign kept but the 25 m CI includes 0, **(ii) fails the shift placebo (81 < 95)**. Not a finding; positive but compatible with a displaced layer (Concepción has 17% green cover, mostly hill forest, so any shifted layer overlaps many routes).
* Concepción walk: numerically meets (i)–(iii), (v) (leave-one-file-out γ between 3.8 and 15.0, post hoc A3). Declared inconclusive in advance (33 routes from 9 files, i.e. at most 9 walkers; CV ΔLL implausible).

## Caveats

Bikeways run along rivers and parks, so exposure and cycleway are confounded and the road-type controls only partly absorb it. Public OSM traces over-represent recreational and sports rides. Walking has 33 routes. No street-tree layer; Concepción has no coastline layer. Node-level map matching (25 m) makes observed routes noisier than generated ones (the length coefficient is positive without controls in Boston); choice sets are exposure-blind generators, not what each person considered. Test B Charles exclusion changes nothing because no Charles trip is a candidate.

## Figures

`fig_gamma.png` (γ and extra metres, commute-type rows, cluster CIs), `fig_gamma_appendix.png` (Charles-only and sinuous), `fig_variants.png` (radius and category, cluster CIs), `fig_placebo.png` (placebo distributions), `fig_testB.png` (Boston only: detour vs available gain). Code: `inference.py` (cluster bootstrap).
