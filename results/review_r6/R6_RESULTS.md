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

## Step 4 (rule fixed before running)
Alternative implausible-walk rule that does not use the network shortest-path distance of the chosen destination: for each walking trip use the straight-line (geodesic, haversine) origin–destination distance between the **recorded trip endpoints** (not zone centroids; the US surveys record the zone only, so the zone-centroid geodesic distance is used there) and the reported duration; drop a walk if the geodesic speed is **> 7 km/h or < 0.5 km/h**. Applied to both halves (fit and test). Results will be appended below.
