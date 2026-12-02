# F1. Regularised destination attractiveness A_d and the engine learning curve

Files: `f1_attractiveness.py`, `e3_fastfit.py`, results `f1_tc.json` / `f1_conc.json` (every row below), logs `f1_tc.log` / `f1_conc.log`. The first Concepción run (not converged, see caveats) is kept as `f1_conc_outer3_unconverged.json/.log`. Stored LLM responses only, no API call. No stored paper table was changed; the numbers below are new.

**Protocol.** Engine = MNL, μ = 1, impedance matrices as published (PI, penalised SP, plain SP); θ = (asc_bike, asc_car, β_walk, β_bike, β_car) and A_d refit on n random fit-half trips (5 reps for n = 30, 100, 300; **2 reps for n = 1000**; the "all" row is one fit on the whole fit half: 9,648 trips Concepción, 21,774 Twin Cities). Three attractiveness estimators:
- **base**: pseudo-count 0.5 (as published).
- **a (additive smoothing, CV)**: same fixed-point estimator with pseudo-count α ∈ {0.5, 2, 8, 32, 128, 512} chosen by 3-fold household cross-validation *inside the n fit trips* (held-out full-choice log-lik, θ fixed at the base fit). No test trip is used.
- **b (log-linear)**: log A_d = Z_d γ with Z = [log distance to the centroid of all zones, its square, log(1 + arrivals in the n fit trips)] (+ log land area for Twin Cities), γ and θ by ML. Only geography and fit-trip counts are used.

Scores: mean log probability of the true option among the 30 (uniform −3.401). "Identical" = the same trips as E3 (Concepción 150, Twin Cities 119) and the stored Sonnet-30 scores (floor 1e-4); d = engine − Sonnet with household-clustered bootstrap CI (B = 5,000). "Held-out half" = the same 30-option choice-set protocol (true destination + 9 popularity-drawn, ×3 modes, same seed) on **all** held-out trips (9,203 Concepción, 23,686 Twin Cities); rep sd in parentheses where reps > 1.

## Headline: engine PI

| | n fit | base: identical LL (d vs Sonnet [CI]) | a (CV α): identical LL (d vs Sonnet [CI]) | b (log-linear): identical LL | held-out half: base / a / b |
|---|---|---|---|---|---|
| **Twin Cities** (Sonnet −2.218) | 30 | −3.37 (−1.15 [−1.70, −0.62]) | −3.49 (−1.27 [−2.20, −0.52]) | −9.07 | −3.41 / −3.44 / −inf |
| | 100 | −2.12 (+0.09 [−0.21, +0.41]) | −2.09 (+0.13 [−0.17, +0.44]) | −3.64 | −2.23 / −2.19 / −3.38 |
| | 300 | −1.78 (+0.44 [+0.26, +0.64]) | −1.81 (+0.41 [+0.22, +0.61]) | −2.63 | −1.83 / −1.88 / −2.62 |
| | 1000 (2 reps) | −1.92 (+0.29 [+0.15, +0.45]) | −1.78 (+0.43 [+0.25, +0.63]) | −2.47 | −1.96 / −1.79 / −2.44 |
| | all (21,774) | **−2.24** (−0.02 [−0.17, +0.13]) | **−1.91** (+0.31 [+0.18, +0.45]) | −2.25 (−0.03) | −2.19 / **−1.90** / −2.22 |
| **Concepción** (Sonnet −2.231) | 30 | −6.60 (−4.37 [−6.01, −2.95]) | −5.08 (−2.85 [−4.01, −1.81]) | −5.00 | −5.60 / −4.46 / −4.50 |
| | 100 | −2.89 (−0.66 [−1.15, −0.21]) | −2.69 (−0.46 [−0.94, −0.03]) | −3.15 | −2.52 / −2.41 / −2.88 |
| | 300 | −2.43 (−0.20 [−0.59, +0.15]) | −2.36 (−0.13 [−0.47, +0.18]) | −2.89 | −2.21 / −2.10 / −2.65 |
| | 1000 (2 reps) | −2.31 (−0.08 [−0.33, +0.15]) | −2.30 (−0.07 [−0.31, +0.14]) | −2.76 | −2.05 / −2.06 / −2.51 |
| | all (9,648) | **−2.42** (−0.19 [−0.43, +0.01]) | **−2.29** (−0.06 [−0.29, +0.14]) | −2.50 (−0.27) | −2.19 / **−2.05** / −2.26 |

The "base / all" rows reproduce the published full-sample engine scores (−2.423 Concepción, −2.238 Twin Cities).

## Is the Twin Cities anomaly gone?
**Largely yes.** With the published pseudo-count the curve is non-monotone and the full-sample engine is the *worst* point from n = 100 up (−2.12, −1.78, −1.92, then −2.24 on all trips; engine beats Sonnet at n = 300 by +0.44 but only ties it with all trips). With CV-chosen α the curve is −2.09, −1.81, −1.78, **−1.91 (all)**: the full-sample engine is no longer worse than the subsample fits by 0.3–0.5 nats, it is within about 0.1 of the best point, comparable to the rep sd (0.06–0.19 at n = 100–300). The CV picks a larger pseudo-count at large n (α = 8 on all trips, 2 at n = 1000) and mostly 0.5 at n ≤ 300 (it occasionally picks 512 at n = 30, i.e. almost-uniform attractiveness). Cause: with 21,774 trips and 0.5 pseudo-count A_d is over-peaked for destination cells with few arrivals, which the popularity-drawn distractor protocol punishes; smoothing removes it. Residual noise remains: n = 1000 uses 2 reps only.

## Do the full-sample numbers change? (report only; nothing was changed in the paper tables)
Yes, modestly in Concepción and substantially in Twin Cities, if A_d smoothing is chosen by CV on the fit half:
- **Twin Cities, PI**: identical-trip LL −2.238 → **−1.907**; engine − Sonnet changes from −0.02 [−0.17, +0.13] (tie) to **+0.31 [+0.18, +0.45]** (engine better, CI excludes 0); held-out half −2.191 → −1.897. SPpen and SP move similarly (−2.265 → −1.923 and −2.254 → −1.925; full list in `f1_tc.json`).
- **Concepción, PI**: −2.423 → **−2.290**; engine − Sonnet −0.19 [−0.43, +0.01] → **−0.06 [−0.29, +0.14]** (the lower bound moves above −0.30, so non-inferiority at δ = 0.30 would now hold by the CI rule, still not at 0.10 or 0.20); held-out half −2.191 → −2.053. SPpen −2.394 → −2.252, SP −2.557 → −2.433. The selected α is 2 on all trips.
- Penalised SP and plain SP behave like PI at "all" (a gains 0.12–0.33 nats), but at small n the ordering of the three impedances is noisy and not stable across cities (e.g. Concepción n = 100: PI −2.89, SPpen −2.77, SP −3.50 with base).

## Method b (log-linear A_d) is not better
It is worse than free A_d with smoothing at almost every n (e.g. Twin Cities all: −2.25 vs −1.91; Concepción all: −2.50 vs −2.29), and unstable for tiny n. At n = 30 in Twin Cities it gives −9.07 on the identical trips and −inf on the held-out half (some test trips receive numerically zero probability from an extreme γ). The geographic covariates (distance to centre, land area, subset arrival count) explain too little of attractiveness; the CV-smoothed free A_d remains the better estimator. Concepción is the only place where b competes: at n = 30 it matches or beats base/a for PI (−5.0 vs −6.6 / −5.1).

## Caveats (important)
1. **Convergence.** θ is refit with a capped number of outer iterations. Twin Cities used 3 outer iterations from a generic start; its "all/base" rows equal the published fit, but small-n fits were not checked for convergence. Concepción with 3 outer iterations from a generic start was clearly not converged (PI "all" −3.47 vs published −2.42); I discarded it (`f1_conc_outer3_unconverged.*`) and reran with a **warm start from the published fit-half θ** and up to 10 outer iterations (a warm start only affects the optimiser's starting point, not the objective, but at n = 30–100 it may favour solutions near the full-data θ; so the small-n Concepción numbers are somewhat optimistic relative to a cold start).
2. The learning curve uses 5 random subsets for n ≤ 300 but **2 for n = 1000 and 1 for all**; CIs are household-clustered on the identical test trips and do not include the variability of which fit trips were drawn (rep sd given in the json).
3. Impedance matrices (PI θ_PI, penalty parameters) are fixed at the published full-fit selection; only θ and A_d are refit.
4. The held-out half is a different (larger) sample than the 150/119 identical trips and has no Sonnet scores; the choice-set protocol is the same.
5. Sonnet sees 30 labelled trips plus popularity from the whole fit half, so rows with small n are not like-for-like in information (as noted in E3).
6. The CV for α uses the model's full-choice likelihood, whereas scoring uses the 10-candidate popularity-drawn protocol; the benefit seen at "all" may be partly specific to that protocol.
