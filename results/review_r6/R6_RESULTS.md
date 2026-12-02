# R6. Nested rival, decomposition and equivalence (cleaned, strict rule; main specification = panel A, bike and car plain = panel B)

Scripts: `r6_mats.py` (recomputes the cleaned walking impedance matrices that were stored in deleted temp folders), `r6_decomp.py <city>` (steps 1–3; reuses the stored stage-2 parameters of `barrido/us_walk_spmode_<city>_strict*.json`), results `r6_<city>_strict.json` (all numbers, plus the 1,000 bootstrap draws of the panel-B total PI − plain SP). No API calls, no refits of stage 2: the stored parameters were used to rebuild the predictions, and **every recomputed test log-likelihood equals the stored one to 5 decimals** for the 3 cities × 2 panels × 3 impedances (key `reproduction` in each json). The recomputed Twin Cities bounded walking matrix (`sp_step` 1.0) equals the stored `tcbounded_walk_step_1.0.npy` exactly. Bootstrap: 1,000 draws over origin zones, seed 0, as in Table 2. Panel A = variant `v1` (walking mode term plain SP, impedance only in the destination logsum for walking, bike and car keep their own impedances); panel B = variant `v2` (bike and car also plain).

## Step 1. The nested rival SP*

SP* = best of {plain SP} ∪ {all log-degree λ and per-crossing step candidates}, per mode, by the stage-1 criterion (fit-half log-likelihood of the single-mode destination model with its best β). Because plain SP is one of the stage-1 candidates (`specs` contains `("sp", None)`), SP* is the penalised rival whenever the best penalised candidate has a higher fit-half log-likelihood than plain SP. It does in all nine city × mode cells:

| City | mode | fit ll, plain SP | fit ll, best penalised | margin | SP* |
|---|---|---|---|---|---|
| Concepción | walk | -3.1646 | -3.1604 | +0.0042 | SPpen |
| Concepción | bike | -4.6637 | -4.6622 | +0.0015 | SPpen |
| Concepción | car | -5.9622 | -5.9423 | +0.0199 | SPpen |
| Twin Cities | walk | -2.9186 | -2.7906 | +0.1281 | SPpen |
| Twin Cities | bike | -4.6991 | -4.6617 | +0.0375 | SPpen |
| Twin Cities | car | -5.5821 | -5.5241 | +0.0581 | SPpen |
| Seattle | walk | -2.8632 | -2.8036 | +0.0596 | SPpen |
| Seattle | bike | -4.2062 | -4.1516 | +0.0547 | SPpen |
| Seattle | car | -4.7175 | -4.6592 | +0.0583 | SPpen |

So **SP* = the SPpen used in Table 2 in every cell**, and PI − SP* equals the K1 rows of Table 2 (re-derived below). Re-fitting with a larger grid cannot change this: the grids already contain a near-plain member (λ = 1/256, step 0.005 km), and plain SP itself, and the selected penalised candidate beats plain SP on the fit half everywhere (by +0.0015 to +0.128 nats per trip). The reviewer's point is nevertheless relevant to *interpretation*: the stage-1 criterion is a single-mode destination likelihood and it ranks the penalised rival above plain SP, yet on the test half of the joint model SP* is **worse** than plain SP in the Twin Cities (−0.061 panel A, −0.134 panel B) and ties it elsewhere (Concepción −0.005 / +0.001; Seattle +0.007 / −0.000). The nested rival chosen by the stage-1 criterion is therefore not the best shortest-path rival on the test half of the joint model; PI − plain SP is the cleaner contrast and PI − SP* is inflated in the Twin Cities by a rival that does not generalise (a larger grid with plain SP would not change this).

## Step 2. PI − plain SP and PI − SP*, decomposed (gain per test trip [95% CI])

ΔLL_joint = ΔLL[log P(m|o)] + ΔLL[log P(d|m,o)], where P(m|o) = Σ_d P(d,m|o). "Mode part" is the contribution of the mode-share term, "destination part" the destination-given-mode term. By-mode rows use the trips of that mode.


### Panel A (main specification)

**PI - plain SP**

| City | total | mode part | destination part | walk (mode / dest) | bike (mode / dest) | car (mode / dest) |
|---|---|---|---|---|---|---|
| Concepción | +0.014 [+0.008, +0.021] | +0.004 [+0.002, +0.007] | +0.009 [+0.004, +0.016] | +0.011 (+0.007 / +0.005) | -0.001 (-0.008 / +0.007) | +0.016 (+0.004 / +0.013) |
| Twin Cities | +0.005 [-0.001, +0.011] | -0.002 [-0.004, -0.000] | +0.007 [+0.001, +0.013] | -0.052 (-0.073 / +0.021) | -0.133 (-0.094 / -0.039) | +0.014 (+0.006 / +0.007) |
| Seattle | -0.002 [-0.010, +0.006] | -0.010 [-0.017, -0.006] | +0.008 [+0.001, +0.014] | -0.008 (-0.031 / +0.023) | -0.102 (-0.131 / +0.029) | +0.004 (-0.000 / +0.005) |

**PI - SP* (nested rival)**

| City | total | mode part | destination part | walk (mode / dest) | bike (mode / dest) | car (mode / dest) |
|---|---|---|---|---|---|---|
| Concepción | +0.018 [+0.012, +0.024] | +0.009 [+0.007, +0.011] | +0.009 [+0.004, +0.014] | +0.013 (+0.015 / -0.001) | +0.019 (+0.010 / +0.008) | +0.021 (+0.005 / +0.016) |
| Twin Cities | +0.066 [+0.056, +0.076] | +0.010 [+0.006, +0.014] | +0.056 [+0.046, +0.065] | +0.441 (+0.387 / +0.054) | +0.063 (-0.007 / +0.070) | +0.033 (-0.023 / +0.056) |
| Seattle | -0.008 [-0.016, -0.003] | -0.000 [-0.006, +0.004] | -0.008 [-0.012, -0.005] | +0.006 (+0.016 / -0.010) | +0.040 (+0.037 / +0.003) | -0.014 (-0.006 / -0.008) |


### Panel B (bike and car also plain)

**PI - plain SP**

| City | total | mode part | destination part | walk (mode / dest) | bike (mode / dest) | car (mode / dest) |
|---|---|---|---|---|---|---|
| Concepción | +0.001 [+0.000, +0.002] | +0.000 [+0.000, +0.000] | +0.001 [+0.000, +0.001] | -0.000 (-0.001 / +0.000) | -0.001 (+0.001 / -0.002) | +0.002 (+0.001 / +0.001) |
| Twin Cities | +0.000 [-0.004, +0.004] | -0.000 [-0.001, +0.000] | +0.001 [-0.004, +0.005] | -0.036 (-0.031 / -0.005) | -0.008 (-0.010 / +0.002) | +0.004 (+0.003 / +0.001) |
| Seattle | -0.006 [-0.018, +0.002] | +0.001 [-0.000, +0.003] | -0.008 [-0.017, -0.000] | +0.001 (-0.008 / +0.010) | +0.019 (-0.012 / +0.031) | -0.009 (+0.004 / -0.013) |

**PI - SP* (nested rival)**

| City | total | mode part | destination part | walk (mode / dest) | bike (mode / dest) | car (mode / dest) |
|---|---|---|---|---|---|---|
| Concepción | -0.000 [-0.000, +0.000] | +0.000 [-0.000, +0.000] | -0.000 [-0.000, +0.000] | +0.000 (+0.000 / +0.000) | +0.001 (+0.001 / -0.000) | -0.000 (-0.000 / -0.000) |
| Twin Cities | +0.134 [+0.118, +0.150] | +0.024 [+0.017, +0.033] | +0.110 [+0.096, +0.122] | +0.834 (+0.754 / +0.080) | -0.035 (-0.160 / +0.125) | +0.076 (-0.036 / +0.112) |
| Seattle | -0.006 [-0.011, -0.003] | -0.001 [-0.001, -0.000] | -0.005 [-0.010, -0.002] | -0.014 (-0.012 / -0.002) | +0.003 (+0.008 / -0.005) | -0.005 (+0.001 / -0.006) |

By-mode cells show the joint gain with its mode and destination parts in parentheses; per-mode intervals are in the json.

Reading (all numbers above):
- **Where the US walking losses come from.** In panel A the Twin Cities walking contrast PI − plain SP is −0.052 [−0.077, −0.028] and almost all of it is the mode part (−0.073), the destination part being +0.021; bike is −0.133 with −0.094 from the mode part. In Seattle the bike loss (−0.102) is mode (−0.131). In panel B the Twin Cities walking loss (−0.036) is again the mode part (−0.031), the destination part ties (−0.005).
- **Concepción:** the panel-A total gain +0.014 splits into +0.004 (mode) and +0.009 (destination); in panel B the destination part is +0.001 and the mode part 0.000.
- **PI − SP\*.** In the Twin Cities the large positive numbers (+0.066 panel A, +0.134 panel B) come mostly from the destination part (+0.056, +0.110) and, for walking, from the mode part of a rival whose walking cost has a very different scale (+0.387 / +0.754): SP* is worse than plain SP, so beating it is not evidence for path summation.

## Step 3. Equivalence (TOST) for the panel-B total PI − plain SP, margin ±0.01 nats per trip

Bootstrap distribution of the total gain; equivalence at the 5% level (two one-sided tests) holds iff the 90% interval lies inside (−0.01, +0.01).

| City | gain | 95% CI | 90% interval | equivalent at ±0.01? | smallest margin with equivalence |
|---|---|---|---|---|---|
| Concepción | +0.0010 | [+0.0003, +0.0016] | [+0.0004, +0.0015] | yes | 0.0015 |
| Twin Cities | +0.0002 | [-0.0041, +0.0045] | [-0.0033, +0.0039] | yes | 0.0039 |
| Seattle | -0.0062 | [-0.0175, +0.0020] | [-0.0152, +0.0009] | no | 0.0152 |

For completeness, the same test for the panel-A totals (PI − plain SP): Concepción gain +0.0137, 90% [+0.0086, +0.0193], not equivalent at ±0.01 (smallest margin 0.0193); Twin Cities gain +0.0050, 90% [-0.0004, +0.0104], not equivalent at ±0.01 (smallest margin 0.0104); Seattle gain -0.0018, 90% [-0.0092, +0.0047], equivalent at ±0.01 (smallest margin 0.0092).

Reading: with only the walking destination impedance varying (panel B), PI and plain SP are statistically equivalent within ±0.01 nats in Concepción (smallest margin 0.0015) and the Twin Cities (0.0039), but **not** in Seattle (90% interval [−0.0152, +0.0009]; equivalence needs a margin of 0.0152). The Seattle point estimate is −0.0062, so a margin of 0.02 would be needed for a claim of equivalence there. The bootstrap treats origin zones as the resampling unit (as in Table 2) and does not include the 50/50 household split.

## Step 4. Cleaning rule that does not use the network shortest-path distance (geodesic rule)

**Rule (fixed before running).** Drop a walking trip (fit and test halves) if its geodesic origin–destination speed, straight-line (haversine) distance divided by the reported duration, is > 7 km/h or < 0.5 km/h. Concepción: straight line between the recorded trip endpoints; Twin Cities and Seattle: between the origin and destination zone centroids (the surveys record only the zone). Trips without a positive reported duration are kept. Script `r6_geo.py`, results `r6_<city>_geo.json`. Stage 1 (walking: 9 θ for PI, plain SP, 9–11 log-degree and 9–11 per-crossing penalised candidates, same grids and criterion as `barrido/refit_clean.py`) and stage 2 were **refit on the geodesic-cleaned halves**; bike and car stage-1 choices are those of the stored runs (only walking trips are removed). For Twin Cities and Seattle the stage-2 optimiser started at the stored strict-rule parameters (warm start: only the start of L-BFGS changes, not the objective); Concepción started cold.

**Share of walking trips dropped** (all walking trips, both halves):

| City | walking trips | geodesic rule | existing strict rule | existing lenient rule | dropped by geodesic and kept by strict | dropped by strict and kept by geodesic |
|---|---|---|---|---|---|---|
| Concepción | 8,553 | **12.5%** | 23.9% | – | 55 | 1,030 |
| Twin Cities | 5,335 | **21.0%** | 35.2% | 6.5% | 0 | 754 |
| Seattle | 23,545 | **25.7%** | 34.5% | 4.1% | 0 | 2,067 |

The geodesic rule is milder than the strict rule (which divides the network distance by the reported time and therefore also removes trips whose recorded route is long) and removes almost a subset of it.

**Stage-1 choices on the geodesic-cleaned fit half**: Concepción: SPpen = sp_logdeg 0.003906, PI θ = 256.0, SP* walking = SPpen; Twin Cities: SPpen = sp_step 0.64, PI θ = 2.0, SP* walking = SPpen; Seattle: SPpen = sp_step 0.16, PI θ = 1.0, SP* walking = SPpen. As before, the penalised rival beats plain SP on the fit half, so SP* = SPpen.

**Results** (gain per test trip [95% CI], origin-zone bootstrap). Geodesic rule first, existing strict rule in brackets for comparison.

| City | Panel | PI − plain SP | PI − SP* | PI − plain SP, mode / destination part | by mode (walk, bike, car), PI − plain SP |
|---|---|---|---|---|---|
| Concepción | A | +0.012 [+0.005, +0.020] [+0.014] | +0.022 [+0.016, +0.028] [+0.018] | +0.001 / +0.011 | +0.001, -0.005, +0.021 |
| Concepción | B | +0.001 [-0.000, +0.001] [+0.001] | -0.000 [-0.000, +0.000] [-0.000] | +0.000 / +0.001 | -0.001, -0.001, +0.002 |
| Twin Cities | A | +0.005 [-0.001, +0.012] [+0.005] | +0.003 [-0.001, +0.006] [+0.066] | -0.002 / +0.008 | -0.048, -0.144, +0.015 |
| Twin Cities | B | -0.000 [-0.005, +0.004] [+0.000] | +0.011 [+0.008, +0.014] [+0.134] | -0.001 / +0.000 | -0.029, -0.010, +0.003 |
| Seattle | A | -0.002 [-0.011, +0.006] [-0.002] | -0.008 [-0.016, -0.002] [-0.008] | -0.010 / +0.008 | -0.009, -0.100, +0.005 |
| Seattle | B | -0.006 [-0.017, +0.002] [-0.006] | -0.006 [-0.010, -0.002] [-0.006] | +0.001 / -0.008 | -0.002, +0.019, -0.008 |

Per-mode intervals and the decomposition of PI − SP* are in the json files. Equivalence (TOST, ±0.01) for the panel-B total PI − plain SP under the geodesic rule: Concepción +0.0006, 90% [+0.0000, +0.0011], equivalent (smallest margin 0.0011); Twin Cities -0.0004, 90% [-0.0038, +0.0033], equivalent (smallest margin 0.0038); Seattle -0.0061, 90% [-0.0150, +0.0010], not equivalent (smallest margin 0.0150).

Reading: **the conclusions do not depend on the cleaning rule.** Every panel-A and panel-B total PI − plain SP under the geodesic rule is within 0.002 nats of the strict-rule value (Concepción +0.012 / +0.0006 against +0.014 / +0.001; Twin Cities +0.005 / −0.0004 against +0.005 / +0.000; Seattle −0.002 / −0.006 against −0.002 / −0.006), the sign pattern of the by-mode and mode/destination decomposition is unchanged (the US walking and bike losses are mode-part losses), and the TOST verdicts at ±0.01 are the same in panel B (equivalent in Concepción and Twin Cities, not in Seattle). PI − SP* is also similar except in the Twin Cities, where the stage-1 selection now picks a different penalised rival (per-crossing step 0.64 instead of 1.0) that is much closer to plain SP, so PI − SP* falls from +0.066 / +0.134 to +0.003 / +0.011: the large Twin Cities PI − SP* of Table 2 depended on a rival that does not generalise.

## Step 5. Exact optimal-route comparator F_opt (Proposition 2), walking only

**Definition and implementation.** For every destination node d (zone nodes of the walking network): c*(u,d) = shortest-path cost (Dijkstra on the reversed graph) and p*(u,d) = total reference probability of **all** shortest paths u→d, by exact dynamic programming on the shortest-path DAG (edge u→v is on the DAG if c(u,v) + c*(v) ≤ c*(u)(1 + 10⁻⁹); solved as a sparse triangular system; P_ref = 1/outdeg(u) per edge, parallel edges counted separately, d absorbing). **F_opt(u,d) = c*(u,d) − log p*(u,d)/θ**, at the same θ as the path integral's walking θ (Concepción 256, Twin Cities 2, Seattle 1). The path integral is F_θ = −log Z_h/θ with Z_h = Z(u,d)/Z(d,d) = total weight of paths ending at the first arrival at d, so F_θ → F_opt as θ → ∞ (Proposition 2). Code `fopt.py`; driver `r6_fopt.py` (strict-rule cleaned halves, stored stage-2 parameters for SP/PI, F_opt variant refit in stage 2 with a warm start at the stored PI parameters).

**Unit test** (`test_fopt.py`): on a 6-node enumerable directed graph with ties, a parallel edge and cycles, for θ = 6, 12, 24, every F_opt(o,d) equals the value computed from the explicitly enumerated shortest paths (max error 4·10⁻¹⁶), every F_θ equals the explicit sum over enumerated paths (truncated at 13 edges; max error 2·10⁻¹⁵), and F_θ − F_opt falls with θ (max 0.0042 at θ = 6, 0.0001 at θ = 12, <10⁻⁴ at θ = 24).

**Diagnostics of the walking matrices (off-diagonal means, km):**

| City | θ | corr(F_opt, F_θ) | F_opt − F_θ | F_opt − plain SP | F_θ − plain SP |
|---|---|---|---|---|---|
| Concepción | 256 | 1.0000 | +0.129 | +1.165 | +1.037 |
| Twin Cities | 2 | 0.8410 | +124.829 | +173.979 | +49.150 |
| Seattle | 1 | 0.8215 | +176.281 | +234.379 | +58.098 |

At θ = 256 (Concepción) F_θ and F_opt practically coincide; at θ = 1–2 (US cities) they differ by 125–176 km on average, because −log p*/θ is large (P_ref = 1/outdeg makes the reference probability of any particular route tiny over the hundreds of edges of a walking route), while F_θ sums over all routes.

**Results** (gain per test trip [95% CI], origin-zone bootstrap, 1,000 draws; main specification = panel A, bike and car plain = panel B). PI − plain SP = (PI − F_opt) + (F_opt − plain SP): the first term isolates what suboptimal routes add to the exact optimal-route comparator; the second is the reference-walk penalty plus the multiplicity of optimal paths. In panel A the F_opt variant keeps the PI bike and car impedances, so PI − F_opt is clean but F_opt − plain SP also contains the PI-versus-SP bike and car difference; the clean decomposition is panel B.

| City | Panel | PI − F_opt | F_opt − plain SP | PI − plain SP | PI − F_opt by mode (walk, bike, car) | F_opt − plain SP by mode |
|---|---|---|---|---|---|---|
| Concepción | A | -0.000 [-0.000, +0.000] | +0.014 [+0.008, +0.021] | +0.014 [+0.008, +0.021] | +0.000, -0.001, -0.000 | +0.011, -0.000, +0.017 |
| Concepción | B | -0.000 [-0.000, +0.000] | +0.001 [+0.000, +0.002] | +0.001 [+0.000, +0.002] | +0.000, -0.000, -0.000 | -0.001, -0.001, +0.002 |
| Twin Cities | A | +0.015 [+0.011, +0.020] | -0.010 [-0.018, -0.002] | +0.005 [-0.001, +0.011] | +0.047, +0.024, +0.012 | -0.099, -0.157, +0.002 |
| Twin Cities | B | +0.019 [+0.014, +0.024] | -0.018 [-0.026, -0.012] | +0.000 [-0.004, +0.004] | +0.059, +0.020, +0.015 | -0.096, -0.028, -0.011 |
| Seattle | A | +0.030 [+0.024, +0.035] | -0.031 [-0.041, -0.022] | -0.002 [-0.010, +0.006] | +0.076, +0.007, +0.021 | -0.085, -0.109, -0.017 |
| Seattle | B | +0.028 [+0.022, +0.033] | -0.034 [-0.044, -0.026] | -0.006 [-0.018, +0.002] | +0.069, +0.013, +0.020 | -0.068, +0.005, -0.029 |

Decomposition into mode and destination parts (PI − F_opt / F_opt − plain SP, total): Concepción panel B: mode +0.0000 / +0.0002, destination -0.0001 / +0.0009; Twin Cities panel B: mode -0.0003 / -0.0002, destination +0.0190 / -0.0183; Seattle panel B: mode +0.0009 / +0.0006, destination +0.0273 / -0.0349 (full by-mode decomposition in `r6_fopt_<city>.json`).

Reading:
- **Concepción (θ = 256):** PI and F_opt are the same model for practical purposes (PI − F_opt −0.000 [−0.000, +0.000] in both panels, within ±0.0003); therefore **all of the path integral's gain over plain SP (+0.014 panel A, +0.001 panel B) is already contained in the optimal-route comparator**, i.e. it comes from the reference-walk penalty and the multiplicity of optimal paths, not from suboptimal routes.
- **Twin Cities and Seattle (θ = 2, 1):** F_opt is a **worse** comparator than plain SP (F_opt − plain SP is negative in both panels), because −log p*/θ is a large and badly scaled penalty; the path integral beats F_opt by +0.015 / +0.019 (Twin Cities, panels A / B) and +0.030 / +0.028 (Seattle), almost entirely in the destination part, and this is the contribution of suboptimal routes. The two effects roughly cancel, leaving PI − plain SP close to zero (Seattle −0.002 / −0.006; Twin Cities +0.005 / 0.000).
- So the near-zero PI − plain SP in the US cities is not "path summation adds nothing": it is a sizeable positive contribution of suboptimal routes (PI − F_opt) offset by an equally sizeable penalty of the exact-optimal reference walk (F_opt − plain SP). At the θ that the data choose in Concepción, there is nothing left to add beyond F_opt.

**Limits:** bike and car F_opt were not computed (only walking; the F_opt variant keeps the PI bike and car impedances in panel A and plain SP in panel B); F_opt uses the same θ as the path integral per city (no separate fit of θ for F_opt); Twin Cities and Seattle use the strict-rule cleaned halves only; the F_opt matrices (`fopt_walk_*.npz`) are not versioned.
