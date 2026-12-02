# E3. LLM non-inferiority from stored responses (Sonnet 5.5, 30-shot vs the engine)

Files: `e3_noninferiority.py`, `e3_fastfit.py` (row-restricted refit, validated), `e3_conc.json`, `e3_tc.json`, logs `e3_conc.log`, `e3_tc.log`. Stored responses only (`llm_costo/out/cache_*`), **no API call, no key read**. Score = log probability of the true option among the 30 (10 candidate destinations × 3 modes), mean per decision, uniform = −3.401. Sonnet floor 1e-4 as published (renormalised). Engine = Feynman PI (MNL, μ = 1, common A_d, the published fit); SPpen and SP also shown. Identical trips = those parsed in every stored method (Concepción 150 as in `LLM_IDENTICAL_TRIPS.md`, Twin Cities 119). Household-clustered bootstrap: households resampled with replacement, B = 10,000, 95% CI = 2.5/97.5 percentiles. The Concepción 150 trips belong to 145 households, the Twin Cities 119 to 104, so clustering widens the CIs only slightly. The means reproduce the published ones (PI −2.423, Sonnet −2.231 in Concepción).

## 1. Paired difference and non-inferiority

Difference d = engine − Sonnet (nats per decision; positive = engine better). Engine is non-inferior for margin δ if the lower bound of the 95% CI of d is above −δ (equivalently, one-sided 97.5% test). I also give the one-sided 95% lower bound and the bootstrap one-sided p-value for H0: d ≤ −δ.

| City | Engine | engine LL | Sonnet-30 LL [95% CI] | d = engine − Sonnet [95% CI] | one-sided 95% lower bound | NI at δ = 0.10 / 0.20 / 0.30 (CI rule) | p (H0: d ≤ −δ), δ = 0.10 / 0.20 / 0.30 |
|---|---|---|---|---|---|---|---|
| Concepción (n = 150) | **PI** | −2.423 | −2.231 [−2.486, −1.989] | **−0.192 [−0.433, +0.011]** | −0.396 | no / no / no | 0.78 / 0.45 / 0.17 |
| | SPpen | −2.394 | | −0.163 [−0.338, −0.002] | −0.310 | no / no / no | 0.76 / 0.32 / 0.062 |
| | SP | −2.557 | | −0.326 [−0.751, −0.029] | −0.661 | no / no / no | 0.91 / 0.73 / 0.50 |
| Twin Cities (n = 119) | **PI** | −2.238 | −2.218 [−2.469, −1.982] | **−0.020 [−0.170, +0.127]** | −0.145 | no / **yes** / **yes** | 0.14 / 0.010 / 0.0002 |
| | SPpen | −2.265 | | −0.047 [−0.194, +0.095] | −0.170 | no / yes / yes | 0.23 / 0.021 / 0.0003 |
| | SP | −2.254 | | −0.036 [−0.189, +0.113] | −0.165 | no / yes / yes | 0.20 / 0.018 / 0.0006 |

Reading:
- **Twin Cities**: the engine is statistically indistinguishable from Sonnet-30 (d = −0.02) and **non-inferior at margins 0.20 and 0.30, not at 0.10** (lower bound −0.17).
- **Concepción**: Sonnet-30 is nominally better by 0.19 nats (CI just includes 0). Non-inferiority is **not established at any of the three margins**, because the lower bound is −0.43 (PI) and the one-sided p at δ = 0.30 is 0.17. Sonnet beats the engine on 41% of trips. The PI engine does not clearly lose either (upper bound +0.011), so the right statement is "inconclusive with n = 150", not "equivalent".
- The 150 / 119-trip samples are small: they can only exclude margins larger than about 0.2–0.4 nats.

## 2. Learning curve: engine refit on n fit trips vs Sonnet's fixed 30-shot score

Engine refit only (no API). The impedance matrices (PI selection of θ_PI per mode) are fixed at the published choice, which was selected on the whole fit half (so the curve does not include re-selecting the network parameter). For n < all, n fit trips are drawn at random from the fit half (reps: 3 for n = 30 and 100, 2 for 300, 1 for 1000; the "all" row is the published fit), asc/β/A_d refit exactly as in the original (`fit_nested`, pseudo-count 0.5), and scored on the same identical test trips. Mean over reps; CIs household-clustered bootstrap on the rep-averaged per-trip scores (they do **not** include sampling variability of which fit trips were drawn; rep sd is given). The row-restricted refit was checked against the full objective: log-likelihood at the published θ agrees to 1e-12.

**(A) Everything refit on n trips (θ and A_d, A_d with pseudo-count 0.5):**

| n fit trips | Concepción: engine LL | d vs Sonnet [95% CI] | rep sd | Twin Cities: engine LL | d vs Sonnet [95% CI] | rep sd |
|---|---|---|---|---|---|---|
| 30 | −10.88 | −8.65 [−11.86, −5.86] | 3.47 | −7.72 | −5.50 [−7.48, −3.73] | 2.49 |
| 100 | −4.99 | −2.76 [−4.40, −1.43] | 1.40 | **−1.77** | **+0.45 [+0.23, +0.67]** | 0.04 |
| 300 | −3.02 | −0.79 [−1.47, −0.23] | 0.08 | −1.82 | +0.40 [+0.22, +0.59] | 0.007 |
| 1000 | −2.22 (1 rep) | +0.01 [−0.24, +0.23] | – | −1.95 | +0.27 [+0.10, +0.44] | – |
| all (9,648 Conc / 21,774 TC) | −2.42 | −0.19 [−0.43, +0.01] | – | −2.24 | −0.02 [−0.17, +0.13] | – |

**(B) θ refit on n trips, A_d fixed at the full-fit-half values** (the destination popularity the LLM prompt also sees from all fit trips; isolates the information in the few trips about the cost parameters):

| n | Concepción: LL | d vs Sonnet [95% CI] | NI δ = 0.10 / 0.20 / 0.30 | Twin Cities: LL | d vs Sonnet [95% CI] | NI 0.10 / 0.20 / 0.30 |
|---|---|---|---|---|---|---|
| 30 | −2.65 | −0.42 [−0.78, −0.13] | no / no / no | −2.98 | −0.76 [−1.71, −0.09] | no / no / no |
| 100 | −2.47 | −0.24 [−0.52, −0.01] | no / no / no | −2.25 | −0.04 [−0.20, +0.13] | no / yes / yes |
| 300 | −2.42 | −0.19 [−0.42, +0.01] | no / no / no | −2.28 | −0.06 [−0.21, +0.09] | no / no / yes |
| 1000 | −2.43 | −0.20 [−0.44, +0.01] | no / no / no | −2.24 | −0.02 [−0.18, +0.13] | no / yes / yes |
| all | −2.42 | −0.19 | no / no / no | −2.24 | −0.02 | no / yes / yes |

Reading:
- A fully refit engine needs a few hundred to ~1,000 trips before it matches the 30-shot Sonnet in Concepción (n = 1000: d = +0.01, but one rep, noisy); with 30–100 trips it collapses (log scores of −5 to −11, far worse than uniform) because the A_d estimated from so few arrivals gives near-zero attractiveness to every destination not seen in the fit trips, so the true destination of a test trip is penalised heavily. This is a limitation of the A_d (pseudo-count 0.5) estimation, not of the cost parameters: with A_d fixed (table B) the engine needs only ~100–300 trips to reach its asymptote (≈ −2.42 Conc, ≈ −2.25 TC), and 30 trips give −2.65 / −2.98.
- The comparison is not like-for-like in what each side sees: Sonnet gets 30 labelled examples plus popularity counts from the **entire** fit half (and shortest-path km); the engine in (A) gets only its n trips. Table B is closer to equal information.
- **Surprising and unexplained in Twin Cities**: the engine refit on 100–1000 trips scores −1.77 to −1.95, clearly **better** than the engine refit on all 21,774 trips (−2.24) and than Sonnet (d up to +0.45, CI excludes 0), reproducibly across reps (sd 0.04). A flatter, smoother A_d (more pseudo-count weight when n is small) seems to help on a choice set whose 9 distractors are drawn by popularity, i.e. the full-data A_d may be over-peaked for this scoring protocol. It is one 119-trip test sample and one fit/test split, so I would not claim an improvement; but it suggests that A_d regularisation should be checked before the paper compares against LLMs.
- The Concepción n = 1000 point (−2.22) is also better than all-trips (−2.42), from a single random subset; with the rep sd of 0.08 at n = 300 this could be partly chance.
