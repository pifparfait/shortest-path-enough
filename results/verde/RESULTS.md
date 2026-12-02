# E6 results: greenery in route and destination choice

Protocol (frozen before estimation) and amendments: [E6_PROTOCOL.md](E6_PROTOCOL.md). Code: `green.py`, `e6a_*.py`, `e6b_*.py`.
Raw outputs: `res_e6a.json`, `res_e6a_diag.json`, `res_e6b_point.json`, `res_e6b.json`. Figure: `e6a_green_routes.png`.

## In plain words
Green does not help predict which streets cyclists take. When the model is allowed to prefer or avoid green streets, the best
weight is zero for the shortest-path model and slightly negative for the path integral, and neither gain survives out of sample.
The three latent classes do improve the fit a lot, but the diagnostic shows they differ in how much each group detours, not in how
much they like green.

## Green layer
Boston–Cambridge: 13,689 trees, 3,545 polygons (182 multipolygon relations); 14.9% of network length is green (km-weighted mean index 0.149).
Green is strongly tied to road type: pedestrian ways 0.52, cycleways 0.30, arterials 0.15, quiet streets 0.05, so quiet residential
streets look "not green" in OSM (street trees are under-mapped there). Gran Concepción: 5,103 trees, 6,781 polygons (the Geofabrik 2025-01-01
shapefile already on the Mac, not downloaded again).

## E6a. Boston–Cambridge bike routes (1,298 routes, 50,072 steps, spatial-block cross-fit, nested block bootstrap B = 1,000)
Gain in out-of-sample log-likelihood per step, 95% CI:

| Contrast (same cost inside each pair) | Primary | C1 no green endpoints (321 routes) | C2 middle steps only |
| --- | --- | --- | --- |
| SP + detour, green − no green | 0.000 [−0.014; 0.000] | −0.018 [−0.026; 0.000] | 0.000 [−0.010; 0.000] |
| Path integral, green − no green | +0.0035 [−0.006; +0.019] | +0.005 [−0.020; +0.027] | −0.0003 [−0.011; +0.007] |
| PI − SP + detour (both with green cost) | −0.010 [−0.044; +0.018] | −0.031 [−0.099; +0.012] | −0.016 [−0.055; +0.011] |

- Selected green weight (bootstrap mean, 95% CI): SP −0.06 [−0.25; 0.13]; PI −0.36 [−0.50; 0.00]. The sign is the opposite of the hypothesis.
  Full-sample likelihood profile: SP peaks at λ = 0, PI is nearly flat with a peak at λ = −0.5.
- Placebo (200 permutations of green among same-type edges in 500 m blocks): SP real gain 0.000 vs placebo p95 0.000 (not exceeded);
  PI real gain 0.0035 vs placebo p95 0.0033 (max 0.0046): at the edge, with a CI containing zero and the wrong sign.
- Sensitivity: untyped cost, trees only and polygons only give the same picture (all gains CI-include 0, trees-only SP −0.004 [−0.009; 0.000]).
  With untyped costs the PI is clearly worse than SP + detour (−0.059 [−0.109; −0.029]).
- **H_a1 (common green weight improves routes): refuted.** **H_a3 (PI does not beat SP + detour with the green cost): holds** (no gain, CI includes 0).
- H_a2 (latent classes): 3 classes win by BIC and improve the fit (+0.045 [+0.033; +0.066] for SP, +0.087 [+0.067; +0.122] for PI per step).
  Exploratory diagnostic, not in the protocol (`res_e6a_diag.json`): the same classes with λ fixed at 0 give the same gain
  (+0.045 [+0.032; +0.062], +0.092 [+0.070; +0.129]); freeing λ per class adds nothing (−0.002 [−0.009; +0.004], −0.002 [−0.006; +0.003]).
  The classes separate direct walkers (circuity ≈ 1.0, ε ≈ 0.05) from winding riders (circuity 1.5–2.7), with similar green exposure (0.15–0.23).
  So H_a2 holds statistically but the heterogeneity is in detour, not in green preference; do not read it as "green lovers".

## Caveats
OSM mappers' tracks are not typical trips; street trees are patchily mapped, so a null is also a statement about the data layer; the 25 m
node matching is coarse; green is confounded with road type (pedestrian ways), which is why the typed and untyped bases are both reported.

## E6b. Gran Concepción walking destinations (EOD 2015, weekday; 8,553 trips: leisure 641, work and errands 1,078, other 6,834)
Home-block cross-fit (99 blocks of 2 km), nested block bootstrap (B = 500, PI θ = 2, λ and β re-selected), 50 placebo layers. Figure: `e6b_green_destinations.png`.

- **Every purpose picks the largest weight on the grid (λ = 2)**: leisure, work and errands, and other trips alike, in both fold directions.
  The test likelihood rises with λ for all of them (PI θ = 2, λ = 2 vs 0: leisure +0.020, work +0.058 per trip). A weight at the edge of the grid
  is not an estimate; the grid was not extended after seeing this (that would be a post-hoc change).
- **H_b1 (leisure weight > work weight): not supported.** λ leisure − λ work = −0.17 [−1.25; +0.63]; the bootstrap shares of positive differences is 9%.
  Bootstrap λ: leisure 1.76 [0.75; 2.0], work 1.93 [1.25; 2.0].
- **H_b2 (leisure weight > 0): not established.** The bootstrap gain over λ = 0 for leisure is +0.099 [−0.170; +0.168] (641 trips are too few); work +0.083 [+0.006; +0.189].
- **The 500 m placebo was too conservative; do not read it as "not green".** It keeps neighbourhood-scale green, which is the scale that matters for trips of km, so it reproduces most of the gain
  by construction (50/50 placebo runs also pick λ = 2; leisure +0.021, work +0.049). The frozen-protocol placebo only shows that the position inside a 500 m block does not matter. See the post-hoc checks below.
- Destination controls: with free destination effects (A_d), and dropping trips to the greenest quartile of cells (D1), the picture is the same
  (all λ = 2; leisure gain +0.097, work +0.072). Leisure = recreation only (332 trips): λ = 2, gain +0.051. These point estimates choose the family on the training half and are noisy.

### Post-hoc checks after the formula review (Amendment 3; exploratory, not confirmatory)
Files: `e6b_theta_check.py`, `e6b_shift.py`, `e6b_shift_summary.py`, `res_e6b_theta_check.json`, `res_e6b_shift_summary.json`.
1. **θ below 1 removes the leisure gain.** With θ allowed down to 0.25, leisure at λ = 0 is as good as the best green fit (test LL −4.387 at θ = 0.25 vs −4.371 for θ = 2 with λ = 1; cross-fit gain of free λ over λ = 0: −0.003).
   So the leisure λ = 2 was standing in for a smaller θ (λ lowers θ·cost). Work and errands keep a gain (+0.040 per trip) with θ free.
2. **Spatial-shift placebo** (whole layer displaced 2–5 km, 30 shifts, PI, λ and β refit each time):
   leisure real gain +0.021 (θ = 2) / −0.002 (θ = 0.25) vs placebo mean +0.006 / −0.003 (33% / 43% of placebo layers do as well or better): **no evidence of a green effect for leisure**.
   Work and errands: real +0.055 (θ = 2) vs placebo mean +0.003, p95 0.024, max 0.031 (0/30 reach it); at θ = 0.25 real +0.040 vs placebo max 0.039 (0/30 exceed it, borderline).
   **So for work and errands the aligned layer carries information that shifted layers do not.** This reverses the direction of H_b1 (work weight ≥ leisure weight), and λ is still at the grid edge.
   What it is cannot be told from these data: the layer is tied to road type and density (quiet residential streets 0.26 green vs arterials 0.10), so it may proxy for low-traffic or low-density streets rather than trees.
3. E6a was not re-run with shifted layers: the real gains there are 0.000 (SP) and +0.0035 (PI) with the wrong sign, so there is nothing for a placebo to test.

### Verdict for E6b
Leisure: no green preference identified. Work and errands: a green-aligned improvement that survives a spatial-shift placebo, at the grid edge, not separable from road-type/density proxies; the protocol hypothesis H_b1 (leisure > work) is not supported and, if anything, reversed. Earlier wording that the effect is "generic" was wrong for work.

## Overall (both cities)
Green layers built from OSM trees and parks do not explain route choice (Boston). In Gran Concepción the only signal is for work and errands, not leisure, and it may be a road-type/density proxy.
Possible reasons, not tested: street trees are under-mapped in OSM, the straight-line edge sampling, the 25 m node matching, GPS tracks from mappers, and 641 leisure trips.
A next step would be a better green source (canopy raster or the Cambridge street-tree inventory) and an unbounded λ range with a prior; a new protocol would be needed.

## Amendment 4: ESA WorldCover canopy (class 10, 10 m), both cities
Protocol in `E6_PROTOCOL.md` (written before computing). Layer: km-weighted mean canopy on Gran Concepción streets 0.46 (the tile includes hill forest and plantations around the city; this is not a street-tree layer).
λ grid −1 … 4 in E6b; Boston kept the original grid (−1 … 2) because the earlier optimum was ≤ 0. Files: `e6c_conc.py`, `e6a_wc_summary.py`, `res_e6c_conc_wc10_.json`, `res_e6c_conc_summary.json`, `res_e6a_wc.json`, figure `e6c_worldcover.png`.

- **Boston–Cambridge routes: null again.** SP + detour −0.007 [−0.014; 0.000]; PI +0.002 [−0.009; +0.017]; selected λ ≤ 0 (SP −0.13 [−0.25; 0.13], PI −0.20 [−0.5; 0.25]). Shifted-canopy placebo (30) p95 +0.0008 / +0.0052, so nothing stands out. H_a1 stays refuted with a second layer.
- **Gran Concepción walking (θ ∈ {0.5, 2}, cross-fit, 30 displaced layers):**
  leisure real +0.083, placebo mean +0.025, p95 +0.064, max +0.079 (0/30 reach it); work and errands real +0.151, placebo mean +0.113, p95 +0.152, max +0.156 (2/30 reach it).
  λ is again at the upper edge (4.0) in both groups, and the displaced layers also pick λ ≈ 3 on average.
- Reading against the pre-written criteria: H_c1 (work effect replicates with canopy) is **not supported**, since the work gain is indistinguishable from displaced layers. For H_c2 (no leisure effect) the real layer beats all 30 placebos, but λ sits at the grid edge, so by the stated rule the leisure effect is **unidentified**, not confirmed.
- Why: with ~46% of street length "canopy", a large λ makes most edges almost free, so λ works as a generic shortening of the network that any layer of similar coverage produces; the aligned part (leisure, +0.06 above the placebo mean) is small and could be hill forest/plantation proximity, a correlate of low density, rather than street greenery.
- Net after both sources: **no replicable green preference**. OSM (trees and parks) gave a work-and-errands signal that did not replicate with WorldCover; WorldCover gave a leisure signal at the grid edge that the OSM layer did not show. A street-level canopy (Cambridge tree inventory for Boston; no equivalent identified for Concepción) would be the clean next layer.
