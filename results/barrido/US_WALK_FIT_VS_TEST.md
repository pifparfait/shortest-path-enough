# US walking: why the penalised rival (and PI) lose to plain SP in the joint model

Script `us_walk_fit_vs_test.py`; results `us_walk_fit_vs_test_tc.json`, `us_walk_fit_vs_test_seattle.json` (faithful: bike and car also take the same impedance family, as in `refit_clean.py`), and `*_walkonly.json` (variant: only walking swapped, bike/car at SP). Logs `log_us_walk_*.txt`.
**What was refitted:** only the joint nested stage 2 (PI, SPpen, SP per city/rule, ~12 fits), re-using the stored walking cost matrices of the `refit_clean` run and the same cleaned fit/test halves and chosen parameters. No stage-1 refit, no stored result or pipeline file changed. The faithful runs reproduce the stored contrasts exactly (e.g. TC strict SPpen−SP walk −0.631, PI−SP −0.279; Seattle strict −0.281 / −0.137).
All numbers are log-likelihood per walking trip. Fit/test walking trips: TC strict 1,644/1,815; TC lenient 2,398/2,591; Seattle strict 7,492/7,929; Seattle lenient 11,008/11,582.

## (1) FIT vs TEST, stage 1 (single-mode walking destination choice, beta and A_d fitted on the fit half)
| city/rule | impedance (param) | stage-1 FIT | stage-1 TEST |
|---|---|---|---|
| TC strict | SP | −2.919 | −3.752 |
| | SPpen (step 1.0 km) | −2.791 | −3.630 |
| | PI (θ=2) | −2.816 | −3.643 |
| TC lenient | SP | −2.822 | −3.663 |
| | SPpen (step 0.64) | −2.726 | −3.529 |
| | PI (θ=2) | −2.738 | −3.550 |
| Seattle strict | SP | −2.863 | −2.977 |
| | SPpen (step 0.16) | −2.804 | −2.896 |
| | PI (θ=1) | −2.802 | −2.897 |
| Seattle lenient | SP | −2.720 | −2.841 |
| | SPpen (log-degree 0.0625) | −2.683 | −2.786 |
| | PI (θ=16) | −2.679 | −2.784 |

In stage 1 SPpen and PI **beat SP on the test half**, by about the same margin as on the fit half (TC +0.12 to +0.14; Seattle +0.06 to +0.08). No overfitting there.

## Joint model, walking cells (all trips' parameters; walking trips only evaluated). Total = destination part + mode part
| city/rule | impedance | FIT total (dest / mode) | TEST total (dest / mode) | TEST − SP |
|---|---|---|---|---|
| TC strict | SP | −5.025 (−4.044 / −0.981) | −5.506 (−4.592 / −0.914) | 0 |
| | SPpen | −5.622 (−4.053 / −1.570) | −6.137 (−4.609 / −1.528) | **−0.631** |
| | PI | −5.298 (−4.000 / −1.298) | −5.785 (−4.541 / −1.244) | **−0.279** |
| TC lenient | SP | −4.870 (−3.930 / −0.940) | −5.251 (−4.472 / −0.779) | 0 |
| | SPpen | −5.230 (−3.927 / −1.303) | −5.715 (−4.471 / −1.244) | **−0.464** |
| | PI | −5.006 (−3.879 / −1.127) | −5.447 (−4.411 / −1.036) | **−0.196** |
| Seattle strict | SP | −4.392 (−3.476 / −0.917) | −4.339 (−3.515 / −0.824) | 0 |
| | SPpen | −4.621 (−3.474 / −1.146) | −4.620 (−3.516 / −1.104) | **−0.281** |
| | PI | −4.486 (−3.479 / −1.008) | −4.476 (−3.516 / −0.960) | **−0.137** |
| Seattle lenient | SP | −4.058 (−3.314 / −0.744) | −4.058 (−3.358 / −0.700) | 0 |
| | SPpen | −4.164 (−3.295 / −0.869) | −4.199 (−3.343 / −0.856) | **−0.141** |
| | PI | −4.080 (−3.294 / −0.786) | −4.097 (−3.338 / −0.760) | **−0.039** |

(PI at the extended θ=0.25 for the lenient runs: TC −0.196, Seattle −0.068 vs SP; in the json as `PI_ext`.)

Findings:
- **The deficit is already present on the FIT half** (TC strict SPpen−SP −0.60 fit vs −0.63 test; Seattle −0.23 fit vs −0.28 test). A model that loses by the same amount in-sample is not overfitting.
- **The destination part is a tie** (differences ≤ 0.02 for SPpen; PI is up to +0.05 better in TC). **Essentially the whole loss is in the mode part** (walk-vs-bike-vs-car share given origin and destination): TC strict −0.61 (SPpen), −0.33 (PI); Seattle strict −0.28, −0.14.

## (2) Is the stage-1 impedance the one used in the joint model, and chosen on the fit half only?
Yes to both. `refit_clean.py` picks SP/SPpen/PI per rule with the walking single-mode destination-choice log-likelihood on the **fit half only** (cleaned), and `M.load` then feeds exactly that cost matrix (same file) into the joint nested model as the walking impedance (also bike/car use their stage-1 picks for the same family). The selection criterion (single-mode destination choice, with its own beta and own A_d) is however **not the criterion of the joint model**, where the same matrix enters the walking utility V_walk = −β_w·C (mode choice) and the logsum that drives destination choice. That mismatch is the issue (see 4).

## (3) Intrazonal and near-zero-distance cells
- Intrazonal trips (origin zone = destination zone) are **removed at data preparation in all three cities, for all modes** (TC: same block group, `prep_tbi.py`; Seattle: same tract, 25,808 intra-tract trips dropped, `E2C_RESULTADOS.md`; Concepción: same r9 cell). The share of intrazonal walking test trips in the models is therefore **0**, and K1 / SPpen−SP / PI−SP on intrazonal trips cannot be computed from the model (the diagonal is excluded from the choice set: `fit_dest`, `probs`, `fixed_point`, `nested_*` all set the diagonal to 0 / −∞ identically for SP, SPpen and PI; no own-zone cost, no diagonal penalty or log-degree term). Treatment is **identical across SP, SPpen and PI**, so it cannot explain the difference. (The raw count of intrazonal walking trips is not stored in a file I could read without re-running prep; the dropped totals above are for all modes.)
- Near-zero cells: no walking test trip has graph distance < 0.1 km in either city (TC: 13 trips < 0.25 km of 1,815 strict; Seattle: 0). Off-diagonal cells with SP < 0.1 km: 0. Bins of SP distance for the walking test trips (TC strict): <0.25 km 13; 0.25–0.5 130; 0.5–1 730; 1–2 680; >2 262.
- Split by SP walking-distance bin (TEST, per trip, rival − SP, dest / mode part; TC strict SPpen): 0.25–0.5 km −0.22/−0.47; 0.5–1 km −0.18/−0.75; 1–2 km +0.11/−0.76; >2 km +0.23/+0.07. PI: −0.05/−0.27; −0.07/−0.42; +0.16/−0.41; +0.18/+0.11. Seattle strict SPpen: 0.5–1 km −0.03/−0.28; 1–2 km −0.03/−0.44; >2 km +0.08/0.00. The mode-part loss concentrates on the 0.5–2 km trips (where most walks are and where walk-vs-car competes); long walks (>2 km) gain slightly.

## (4) Conclusion
Overfitting is excluded: (i) the rivals win on the TEST half in stage 1; (ii) they lose by the same amount on the FIT half of the joint model; (iii) 1–2 free parameters on 1.6–11k walking trips cannot produce −0.3…−0.6 nats per trip. Intrazonal handling is also excluded (removed identically for all impedances; no near-zero cells).
The mechanism is an **impedance-scale/mode-choice mismatch**: stage 1 selects the penalised impedance because it improves *destination* choice (a per-crossing step of 1.0 km in TC makes the median walking cost of a test trip 26 km against 1.0 km of plain SP; PI median 7.7; Seattle strict 7.6 and 15.2), and that inflated, crossing-count-dominated cost is then used as the walking *distance/effort* variable in the walk-vs-bike-vs-car utility with a single linear coefficient β_w (fitted β_w 0.10 vs 1.98 for SP in TC). Crossing counts are a poor linear proxy for walking effort in mode choice (and bike/car matrices of the same family are swapped too), so the mode share given (o,d) is predicted worse (mode part −0.3 to −0.6 in TC) while the destination part is unchanged. The more penalised the rival (SPpen > PI), the larger the loss, consistent with the ordering of median cost. So the negative US walking contrasts are a **pipeline-structure artefact of using one stage-1 destination-choice-selected impedance inside a joint mode model**, not evidence that the penalised/PI walking structure is worse for destination choice; stage-1 and the destination part of the joint model both show PI ≳ SPpen ≳ SP or ties on the test half.
Caveat: I did not test a joint model where the mode-choice term uses SP distance while destination choice uses the penalised impedance; that would be the direct confirmation (a refit of the joint model with a different specification, outside this job).
