# E6 protocol: does greenery shape route and destination choice?

Fixed on 10 Nov 2026 BEFORE any green-weight estimate was computed. Nothing run before this
point counts as confirmatory. Only descriptive layer counts (trees, polygons, share of green edges) are
looked at before the freeze; no model likelihood is evaluated.

## 0. Green layer (identical in both cities)
- Trees: OSM `natural=tree` points. Polygons: `leisure` in {park, garden, nature_reserve};
  `landuse` in {forest, grass, meadow, village_green, recreation_ground}; `natural` in {wood, grassland}
  (Boston: `osm.osm.gz`, multipolygon relations assembled; Gran Concepción: Geofabrik Chile 2025-01-01
  shapefile, layers `natural_free_1` fclass tree, `landuse_a`, `pois_a` fclass park).
- Edge index g_e in [0,1]: share of sample points (every <=10 m on the straight line between the edge's end nodes)
  that are inside a green polygon or within 15 m of a tree. Connector edges: g = 0.
- Cost used by EVERY model in a city: c_e = L_e * m_kind * exp(-lambda * g_e). lambda > 0 means green is
  attractive, lambda < 0 repulsive. lambda grid: -1, -0.5, 0, 0.25, 0.5, 0.75, 1, 1.5, 2.
  m_kind fixed: Boston bike (cycleway 0.8, arterial 1, pedestrian 1.5, contraflow 2; the best typed PI of R2);
  Concepción walking: all 1 (length only, as in the stable E1 re-run).
- Sensitivity layers (reported, not primary): trees only, polygons only, Boston with m_kind = 1.

## E6a. Boston-Cambridge routes (bike GPS, ~1,296 routes)
Hypothesis H_a1: a common green weight lambda > 0 improves out-of-sample route likelihood.
Hypothesis H_a2: latent classes with different lambda_k improve it further.
Hypothesis H_a3: with the green cost, the path integral (PI) does not beat shortest path + detour.
Models (same c_e inside each):
 M0 SP + detour eps, lambda = 0 (R2 winner); M1 SP(c_lambda) + detour eps; M2 PI(c_lambda), theta grid 0.5..64 (R2 grid);
 M0' PI lambda = 0. M3, M4 = M1, M2 as K-class latent mixtures (K in 1,2,3, class-specific (lambda_k, eps_k) or (lambda_k, theta_k),
 constant mixing weights, K chosen by training BIC; classes are then profiled by route shape: circuity, length, green share).
 Route likelihood = product of per-step probabilities as in `rutas/r2_gps.py`.
Split: spatial-block cross-validation. Blocks = 2 x 2 km squares of the route's origin; 2 folds assigned by block with
seed 2015; cross-fitted (fit on one fold, evaluate on the other, then swap; pooled LL per step).
Inference: nested spatial block bootstrap, 1,000 resamples of blocks, re-selecting lambda (and eps, theta, K, classes)
on each resampled training half, evaluating on the resampled test half. 95% percentile CI.
Destination-attractiveness controls (route choice is conditional on the destination, but a park destination mechanically
raises g at the route end): (C1) drop routes whose origin or destination node is within 50 m of a green polygon;
(C2) score only steps farther than 200 m (along the route) from both ends; (C3) both. Primary = all routes, all steps.
Placebo: 200 permutations of g among edges of the same kind within the same 500 m block, full refit each time;
the real gain must exceed the 95th percentile of the placebo gains.
Refutation criterion for H_a1: the CI of the test-LL gain M1-M0 (per step) includes 0, or lambda-hat <= 0, or the gain
is not above the placebo 95th percentile, or it disappears (CI includes 0) in C1 or C2. If so, "no evidence of a green
preference in routes" is the reported conclusion. H_a2 needs the mixture to beat the best K=1 model (CI excludes 0).
H_a3 is judged by the CI of PI - SP+detour (both with the green cost); null results are reported as such.

## E6b. Gran Concepción walking destinations (EOD 2015, weekday)
Purpose groups fixed in advance: leisure = {6 visit, 9 eat/drink, 13 recreation}; work and errands = {1, 2 work, 12 errands};
other = all remaining codes (reported but not part of the hypothesis).
Hypothesis H_b1: lambda_leisure > lambda_work. Hypothesis H_b2: lambda_leisure > 0.
Model: P(d|o) proportional to A_d exp(-beta * C_od), fitted separately by purpose group (own A_d, beta, lambda),
C = F_theta (stable PI, theta in {1, 2}) with the green cost, and SP with a per-intersection penalty mu = 0.16 km as rival
(same c_lambda). Destination attractiveness: A_d is a free destination effect per cell and group (arrival marginals matched,
alpha = 0.5), so a park as destination is absorbed; further control (D1): drop trips whose destination cell is in the
top quartile of cell greenness and re-estimate; (D2) leisure = {13} only.
Split: households 50/50 by SPATIAL block of the household's home cell (2 x 2 km), seed 2015, cross-fitted.
Inference: nested block bootstrap (blocks of origin, 500 resamples, beta locally re-selected, lambda re-selected).
Placebo: g permuted among edges within 500 m blocks (50 permutations).
Refutation: H_b1 refuted if the CI of lambda_leisure - lambda_work includes 0 or the sign is negative; H_b2 if the
CI of the out-of-sample LL gain over lambda = 0 for leisure includes 0. Nulls are reported.

## Declarations
- Geofabrik Chile 2025-01-01 shapefile is already on the Mac (661 MB zip + extracted layers); it contains 5,103 trees and
  9,242 landuse polygons in the study bbox, so it was not downloaded again.
- Only aggregate results leave the Mac. Figures in English.
- Any deviation after this freeze is listed as an amendment with date and reason.

## Amendment 1 (10 Nov 2026, before any result was read)
- Checked `pifparfait/h3-urban-mobility-benchmark` for reusable green or land-use layers: it only holds OSM POIs
  (`cambridge_osm_pois.csv`), the city boundary and an H3 r9 population table; no tree, park or land-use layer.
  The green source stays OSM (`osm.osm.gz`, Geofabrik shapefile). The H3 r9 grid of that repo matches the one used in E6b.
- E6b bootstrap re-selects lambda and beta on every resample but fixes the family at PI theta = 2 (the E1 stable optimum);
  point estimates choose (family, theta, lambda) on the training half.
- E6b placebo permutations: 50, PI theta = 2 only. E6a placebo: 200 permutations, K = 1 models (SP and PI).

## Amendment 2 (10 Nov 2026, compute only, no result read)
- E6b bootstrap: target 500 resamples, but the Mac was saturated by other processes, so the stopping rule is fixed now:
  summarise whatever has finished once at least 200 resamples are done, and report the number actually used.
- Point estimates and E6a are not affected.
- Numerical change (same estimator, no result-dependent choice): destination-model fits run on origin cells with trips only, IPF tolerance 1e-3 (80 iterations);
  the E6b point estimates and the bootstrap were recomputed with it, because the first implementation was too slow for the bootstrap.

## Amendment 3 (10 Nov 2026, AFTER results; everything below is post-hoc and exploratory)
Formula review requested by Parfait after the null results. Findings: (1) the 500 m same-type permutation placebo preserves neighbourhood-scale green and is
too conservative for E6b (trips of km); (2) E6b theta grid starts at 1, the E1 walking optimum was at the lower edge, and lambda > 0 lowers theta*cost, so lambda = 2 may stand in for theta < 1;
(3) green changes the street-vs-connector balance (connectors have green 0). Checks run (and only these): E6b with theta in {0.25, 0.5} added;
a spatial-shift placebo (whole green layer displaced by a random 2-5 km vector, keeps spatial structure, breaks alignment) in E6b and E6a. The frozen results above are not replaced; these are reported next to them.

## Amendment 4 (10 Nov 2026, approved by Parfait; written before computing any canopy-based result)
Second green source: ESA WorldCover 10 m v200 (2021), tiles S39W075 (Gran Concepción) and N42W072 (Boston–Cambridge), downloaded from the public ESA S3 bucket (52 MB and 50 MB).
- Canopy index g_wc,e = share of edge sample points (every <= 10 m) falling on WorldCover class 10 (tree cover). Secondary: classes 10 + 30 (tree + grassland).
- Same cost c_e = L_e * exp(-lambda * g_wc,e); lambda grid extended to -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4 (the OSM grid hit its upper edge).
- Hypotheses (E6b, walking): H_c1 the aligned effect for work and errands found with the OSM layer replicates with canopy; H_c2 no effect for leisure.
  Refutation: the cross-fitted gain of free lambda over lambda = 0 (theta free over {0.5, 2}) is not above the 95th percentile of 30 spatial-shift placebos (layer displaced 2-5 km, same refit),
  or lambda is at the grid edge again (then reported as unidentified). Reported whatever the result.
- Boston-Cambridge routes: same test with the canopy layer (K = 1 models, SP and PI; spatial block cross-fit, block bootstrap), shifted-layer placebo with 30 displacements.
- Commit rule from now on: author and committer Parfait Atchade, no Claude co-author lines.
