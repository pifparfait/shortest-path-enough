# R7 (c): route dispersion estimated on GPS routes (theta_R) against destination-calibrated theta_D (Concepción)

theta_R = 8 for walk, bike and car: the per-step theta of the plain path integral fitted on Concepción GPS routes (rutas/r2_concepcion_*.json; 35 walk, 196 bike and 83 car routes; grid 0.5 to 64). theta_D = 1, 32, 1. Same policy form; demand = the 1,000,000 agents of the scaling run (draw seed 777). Scripts: code/review_r7/r7_routes.py, r7_turns.py.

## Sampled routes (20,000 per mode, same agents for both theta)

| Mode | theta | Revisits a node | Immediate backtrack | Cost / SP mean | p95 | Mean length km | Mean SP length km |
|---|---|---|---|---|---|---|---|
| walk | D = 1 | 97.6% | 97.4% | 3.71 | 7.21 | 4.06 | 1.25 |
| walk | R = 8 | 84.5% | 83.9% | 1.41 | 2.04 | 1.67 | 1.25 |
| bike | D = 32 | 73.3% | 73.0% | 1.08 | 1.19 | 2.99 | 2.80 |
| bike | R = 8 | 95.1% | 94.8% | 1.38 | 1.83 | 3.69 | 2.80 |
| car | D = 1 | 99.2% | 99.1% | 2.28 | 4.18 | 14.10 | 7.53 |
| car | R = 8 | 94.3% | 93.8% | 1.21 | 1.53 | 8.63 | 7.53 |

## Expected link flows against all-or-nothing shortest path (exact expectation, all agents)

Correlation over all directed edges of the mode network. SP assignment uses one shortest path per origin-destination pair (ties broken by Dijkstra), so part of the share on edges SP does not use comes from equal-length alternatives.

| Mode | theta | Correlation with SP | Person-km / SP person-km | Share of traversals on edges SP does not use | Share of person-km on those edges |
|---|---|---|---|---|---|
| walk | D = 1 | 0.579 | 3.254 | 34.5% | 29.3% |
| walk | R = 8 | 0.669 | 1.341 | 22.9% | 17.1% |
| bike | D = 32 | 0.650 | 1.070 | 16.7% | 13.3% |
| bike | R = 8 | 0.568 | 1.321 | 24.7% | 19.9% |
| car | D = 1 | 0.665 | 1.873 | 31.5% | 22.6% |
| car | R = 8 | 0.776 | 1.146 | 13.9% | 7.7% |

## Turning shares at the Cambridge intersections (observed counts, bike)

Same data and procedure as rutas/r1_conteos.py (17 intersections, 128 arms). theta_R: 16 (fitted on Boston-Cambridge GPS) and 8 (Concepción).

| Model | Turning-share error (lower is better) | Spearman of arm volumes |
|---|---|---|
| Shortest path | 0.276 | 0.483 |
| Path integral, theta = 32 (value used before) | 0.263 | 0.413 |
| Path integral, theta_R Boston (16) | 0.273 | 0.351 |
| Path integral, theta_R Concepción (8) | 0.279 | 0.328 |

Error reduction against shortest path (bootstrap over intersections): theta = 16 +0.003 [-0.038, +0.035]; theta = 8 -0.003 [-0.052, +0.045]; theta = 32 +0.013 [-0.017, +0.044].
