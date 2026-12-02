# UAA rival vs the path integral — results (walking, Gran Concepción)

Protocol: `UAA_PROTOCOL.md` (commit `6356729`, fixed before any comparison). Code: `uaa_network.py`, `run_eod_uaa.py`, `fig_uaa.py`.
Results: `res_eod_uaa.json`. Figure: `figuras/uaa_rival.png`. Walking trips only: 4 456 fit, 4 097 test, 1 682 H3 r9 cells, E2 household split (seed 2015).
Bootstrap: 1 000 draws over origin cells, `default_rng(0)`, same draws as E1/E2.

## What UAA computes, and how it enters the model

UAA's access score at a network location is the **distance tier of the nearest POI** (3, 2, 1 within 400, 800, 1200 m; 0 beyond), found by multi-source
Dijkstra on its own street graph. It is not an accumulated count, not weighted and has no decay. A single destination cell as the supply gives the tier of
network distance, so the origin–destination version is a **step function of network distance with UAA's cuts**.

- **R1**: bands ≤400, 400–800, 800–1200, >1200 m (3 free β). Strict UAA cuts.
- **R1x**: adds cuts at 2 000, 3 000, 5 000 m (6 free β). The extra cuts are ours, not UAA's. Primary rival (see protocol).
- **R1b**: the UAA score (0–3) as a linear covariate (1 β).
- **SP_UAA**: continuous distance on the UAA network (control for network vs impedance).

Network: UAA `walk` profile from `chile-250101.osm.pbf` (same extract date as the E2 shapefile), BBOX of `run_eod.py`: 446 260 nodes, 7 234 km of street (undirected),
connected for all 2.83 M cell pairs. Cell centres attach to the graph as in E2 (up to 4 nodes within 150 m); 122 of 1 682 cells have their nearest node farther than
150 m (64 farther than 500 m; median snap 29 m). Median test-trip network distance 0.78 km; 73 % of test trips are ≤1.2 km, 6 % are >3 km, 3.5 % are >5 km.

## Main table (walking test log-likelihood per trip, P(d|o))

| Model | Params | Test ll/trip | Fit ll/trip |
| --- | --- | --- | --- |
| R1 strict UAA tiers | 3 | −4.620 | −4.168 |
| R1b linear UAA score | 1 | −5.037 | −4.533 |
| **R1x extended tiers (UAA network)** | 6 | **−3.968** | −3.501 |
| R1x_E2net (same bands, E2 shapefile network; Amendment 1) | 6 | −3.959 | −3.501 |
| SP_UAA (continuous, UAA network) | 1 | −4.101 | −3.663 |
| SP (E2) | 1 | −4.060 | −3.635 |
| SPpen (E2, Am1: log-degree λ = 2) | 1 | −3.991 | −3.581 |
| PI (E2, θ = 1) | 1 | −3.984 | −3.571 |

Every model is refit by continuous maximum likelihood (β), with A_d free per cell as in E1/E2. For the three E2 impedances the refit reproduces the E1-style grid
values: test ll PI −3.984 (grid −3.986), SPpen −3.991 (−3.992), SP −4.060 (−4.063).

## Differences (test log-likelihood per trip, 95 % CI)

| Comparison | Δ | 95 % CI |
| --- | --- | --- |
| **PI − R1x** | −0.016 | [−0.054, +0.022] |
| PI − R1 (strict UAA) | +0.636 | [+0.556, +0.720] |
| SPpen − R1x | −0.024 | [−0.053, +0.007] |
| SPpen − R1 | +0.628 | [+0.555, +0.706] |
| R1x − SP | +0.092 | [+0.026, +0.171] |
| R1x − SP_UAA | +0.133 | [+0.068, +0.211] |
| SP_UAA − SP (network effect, continuous) | −0.041 | [−0.069, −0.018] |
| R1 − R1x | −0.652 | [−0.717, −0.592] |
| R1b − R1x | −1.070 | [−1.131, −1.008] |
| PI − SP_UAA | +0.117 | [+0.073, +0.166] |
| PI − SPpen | +0.007 | [−0.017, +0.028] |
| PI − SP | +0.076 | [+0.038, +0.123] |
| *Amendment 1, post hoc:* PI − R1x_E2net | −0.025 | [−0.064, +0.011] |
| *Amendment 1:* SPpen − R1x_E2net | −0.033 | [−0.060, −0.001] |
| *Amendment 1:* R1x_E2net − R1x (network effect, step) | +0.009 | [−0.006, +0.024] |

## By shortest-path distance band (E2 SP distance of the test pair; contribution to the total difference per test trip)

PI − R1x (UAA network):

| Band | Test trips | Contribution | 95 % CI |
| --- | --- | --- | --- |
| 0–1 km | 2 674 | −0.059 | [−0.071, −0.047] |
| 1–2 km | 1 009 | +0.049 | [+0.037, +0.061] |
| 2–3 km | 173 | +0.029 | [+0.024, +0.036] |
| 3–5 km | 93 | −0.000 | [−0.006, +0.006] |
| >5 km | 148 | −0.035 | [−0.069, −0.004] |

With R1x on the E2 network the pattern is the same: 0–1 km −0.071, 1–2 km +0.036, 2–3 km +0.033, 3–5 km +0.001 (CI includes 0), >5 km −0.024 (CI includes 0).
Contributions sum to the total difference; the CIs of the bands are not additive.

## Reading against the criterion fixed in the protocol

1. **R1x is a credible rival**: PI − R1x has a CI that includes 0 (−0.016 [−0.054, +0.022]). The path integral does **not** beat tiered accessibility with
   extended tiers on walking destination choice here. The data do not say that R1x is better either: it is a tie, within ±0.05 per trip.
2. **The strict UAA cuts (R1) lose clearly**: PI − R1 = +0.64 [+0.56, +0.72]. Beyond 1 200 m the model cannot tell destinations apart, and 27 % of test trips are
   longer than that. This says UAA's own tiers are too short for destination choice; it does not say tiers fail as a family.
3. **Where the two differ**: PI is better at 1–3 km (+0.049 and +0.029 per test trip, CIs exclude 0), worse below 1 km (−0.059) and, on the UAA network, beyond 5 km
   (−0.035; 148 trips). The earlier finding that the PI advantage over penalised shortest paths sits at >3 km is not what the comparison with R1x shows; R1x has a
   free coefficient in each distance band, which absorbs distance effects that one θ cannot.
4. **Network**: with a continuous distance, the UAA network predicts worse than the E2 shapefile network (SP_UAA − SP = −0.041 [−0.069, −0.018]). With tiers the
   difference is small (R1x_E2net − R1x = +0.009, CI includes 0). The R1x tie with PI is not an artefact of the weaker UAA network.
5. PI − SPpen is +0.007 [−0.017, +0.028] in this single-mode walking model (A_d free), a tie. The larger gaps of E1/E2 (+0.028 in E1, +0.036 to +0.039 walking in
   the nested model) came from other models and splits; this refit does not contradict them but does not reproduce a significant gap.
   (SPpen − R1x_E2net = −0.033, CI [−0.060, −0.001]: marginal evidence that tiers beat the penalised shortest path on the same network.)

## Limitations and problems of comparability

- **Parameters**: R1x has 6 free coefficients; PI, SPpen and SP have 1 (θ or λ chosen on the fit households in E2, β by ML). A tie with a flexible model is
  the stronger statement for PI per parameter, but the fit-likelihood gap (R1x −3.501 vs PI −3.571) shows R1x is more flexible in the fit sample.
- The extra cuts (2 000, 3 000, 5 000 m) are ours, fixed in the protocol before the results, not UAA's. The conclusion about UAA proper is the R1 line.
- **Network**: UAA `walk` (PBF, highway whitelist plus `foot=yes`, one-way ignored) vs the E2 shapefile network (all but motorways). Controlled by SP_UAA and R1x_E2net.
- **Not done**: (a) UAA's native `AccessibilityAnalyzer.run` + `to_h3` was not run. `to_h3` needs `geohierarchy`, which is a sibling local repository of UAA and not installable
  from PyPI. The equivalence check of the protocol (20 destination cells, native tier vs matrix tier) is pending: it needs UAA to execute on the Mac.
  (b) Bike, car and POI layers, as agreed in the reduced scope. (c) The nested joint model.
- **Convention for A_d**: E1/E2 use `fit_dest` (200 updates, no convergence to the pseudo-count fixed point). The primary results use the same routine. A first pass with a
  fully converged A_d (and a 60-iteration cap that three fits hit) gave lower test likelihood for every model (e.g. PI −4.027 vs −3.984; PI − R1x −0.032 [−0.081, +0.011]),
  same reading. That pass is not kept as a result file; a clean converged-A_d rerun was stopped for time. The rule in the protocol ("A_d by fixed point, as `fit_dest`") was read as the E1/E2 routine; this is an interpretation recorded as Amendment 2.
- 122 cells (7 %) have their nearest node beyond 150 m; the 0.5 pseudo-count in A_d and the 4-node connectors are as in E2.
- Single split, single city, single mode, one-stage walk trips only. Intervals are over origin cells; they do not cover model-choice uncertainty.

## Amendments (dated 13 November 2026, after seeing results)

1. **R1x_E2net** (post hoc): same R1x bands on the E2 shapefile shortest-path distance, to separate network from impedance. Added after SP_UAA − SP came out negative.
2. **A_d routine**: primary fit uses `E.fit_dest` (as E1/E2) after a first pass with a converged fixed point showed that the two conventions differ by 0.003–0.01 in fit
   likelihood and 0.04 in test likelihood for PI. Only the E1/E2 routine is kept. The 60-iteration cap of the first alternating fit was raised to 500 (tolerance 1e-8) because three fits hit it.
