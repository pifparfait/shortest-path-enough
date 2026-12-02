# Frozen prediction — K1_joint for New York walk units

Frozen 2026-11-13, **before any NYMTC trip data were downloaded or opened**. Network (Geofabrik NY, built with frozen `red_tc.construir`), seed 2015, 400 pairs, 0.5–5 km, tol. 1.10; see `NYC_PROTOCOL.md`.

## R3 (walk), computed
| Unit | nodes | α | R2 circuity | **R3** | no-alt share |
|---|---|---|---|---|---|
| Brooklyn (Kings) | 185,296 | 0.235 | 1.178 | **0.920** | 0.055 |
| NYC whole | 578,516 | 0.230 | 1.201 | **0.790** (391 pairs) | 0.130 |
| Manhattan (New York) | 78,245 | 0.248 | 1.162 | **0.773** | 0.153 |
| Queens | 242,115 | 0.226 | 1.188 | **0.739** | 0.168 |
| Bronx | 72,075 | 0.210 | 1.195 | **0.643** | 0.188 |

Reference walk points: Twin Cities 0.388 (K1_joint +0.310, rival artefact, excluded), Seattle 0.367 (+0.103), Massachusetts 0.301 (unknown), Concepción 0.155 (+0.039), Andorra 0.098.
Every New York unit lies **above all existing walk points** (R3 0.64–0.92 vs ≤ 0.39).

## Prediction (same rule as Massachusetts: R3 above all points ⇒ K1 above the max)
Using the points with a valid K1_joint (Concepción, Seattle; TC excluded), the maximum is Seattle **+0.103**.
- **Rank/magnitude:** K1_joint(walk, nested PI − nested SP-pen) > **+0.103** for NYC whole, Manhattan and Brooklyn (and for Queens and Bronx if run). No upper bracket.
- **Sign:** K1_joint > 0 in each unit.
- **Within-NYC order (secondary, weak):** R3 order Brooklyn > NYC ≈ Manhattan > Queens > Bronx; sampling SE of R3 ≈ 0.02, so only Brooklyn > Bronx is a claimed ordering (K1_joint(Brooklyn) > K1_joint(Bronx), if both are run).
- **Pass:** K1_joint > +0.103 for NYC whole, Manhattan and Brooklyn. **Fail:** any of the three ≤ +0.103 (a positive sign below +0.103 is a rank failure, reported as such).
- Pass/fail is on the point estimate; the bootstrap-by-household CI is reported alongside.

## Caveats (declared now)
- On the existing points ρ(R3, K1) ≈ 0 (REDUNDANCY_RESULTS.md); a pass here is **weak evidence**, since the rule extrapolates a relation the data did not support, and a fail would end the hypothesis in this form.
- The NYMTC RHTS is from **2010/11**, while the OSM network is a **2026** snapshot (declared limitation).
- Staten Island is not strongly connected to the rest of the walk network in OSM (bridges/ferries), so the largest component excludes it; the "NYC whole" unit is effectively the four other boroughs. Borough pairs require both ends inside the county, but shortest paths may leave it.
- R3 saturates near 1 for very dense grids; K1 may saturate too, which would make "> +0.103" a difficult bar for a different reason.
- K1_joint will be computed later with the E2 joint-model protocol (joint destination + mode, 50/50 household split, nested PI vs nested SP-pen), not with the stage-1 K1s.
- Small deviation from `REDUNDANCY_PROTOCOL.md`: `redundancy.measures` got an optional node mask (default None = unchanged behaviour); data downloaded to `~/Documents/redundancy_nyc_data` (Geofabrik 811 MB zip, Census cb_2023 county 500k), outside git.
