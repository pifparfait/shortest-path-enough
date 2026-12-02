# E8: preference heterogeneity by person/trip type (Concepción EOD 2015, Twin Cities TBI 2023)

Protocol: `E8_PROTOCOLO.md` (fixed 2026-11-11 before estimation). Code: `e8_data.py`, `e8_lib.py`, `run_e8a.py`, `analyze_e8a.py`, `run_e8b.py`, `analyze_e8b.py`. Raw: `res_e8.json` (`res_e8a.json`, `res_e8b.json`), logs in `logs/`. Figures: `fig_e8_segments.png`, `fig_e8_theta_purpose.png`.

## Plain reading
1. **Letting mode betas and mode constants differ by segment helps only a little**: +0.001 to +0.007 log-lik per trip out of sample, with the largest gains for purpose (work/study vs other) and time of day in Concepción and for purpose in Twin Cities. Age gives nothing; income and gender are small. These gains are 4–10 times smaller than the impedance effect (PI − SP-penalised, K1 = +0.030 / +0.032).
2. **The heterogeneity gain does not depend on the impedance**: it is the same with PI and with SP-penalised (differences ≤ 0.0004). Heterogeneity does not substitute for the path-integral impedance, and the PI gain does not shrink once segments are allowed (PI − SPpen with segment-specific parameters = pooled value, same model).
3. **The gain comes from the mode constants, not from the betas.** The fitted β_m are nearly identical across segments (e.g. Concepción walk 0.20 vs 0.22 per km); what differs are the bike/car constants (e.g. car constant −2.7 for work/study vs −3.0 for other).
4. **θ by purpose (walk, car): not identified.** The profiles are flat and noisy; best θ sits on the lower grid edge in most cases. The hypothesis "non-work trips have lower θ" is **not supported** (Concepción walk: best θ 0.016 for work/study vs 0.088 for other, i.e. the reverse, with overlapping 95% bands). Car shows no purpose difference. This agrees with BARRIDO.md (θ and β trade along a ridge; θ not identified).

## A) Segment-specific parameters (held-out log-lik gain per trip, segment − pooled, 95% household-bootstrap CI)
M1 = per-mode attractiveness A_{d,m} (best TC model); M2 = common A_d (Concepción's best). Extra parameters: 5–6 (2 segments), 10–12 (3 segments). All fits converged, none at a bound. Pooled refits reproduce E2/E2B (Concepción PI/M1 −6.1810, PI/M2 −6.1538, SPpen/M1 −6.1923, SPpen/M2 −6.1840; TC PI/M1 −6.1735, PI/M2 −6.2180; SPpen differences ≤ 2e-4).

| City | Segmentation (status) | PI, M1 | PI, M2 | SPpen, M1 | SPpen, M2 |
|---|---|---|---|---|---|
| Concepción | purpose, 2 groups (primary) | +0.0041 [0.0021, 0.0060] | +0.0034 [0.0015, 0.0052] | +0.0045 [0.0026, 0.0064] | +0.0041 [0.0023, 0.0058] |
| Concepción | time of day (primary) | +0.0059 [0.0033, 0.0089] | +0.0052 [0.0025, 0.0080] | +0.0058 [0.0033, 0.0086] | +0.0051 [0.0024, 0.0079] |
| Concepción | purpose, 3 groups (expl.) | +0.0074 [0.0044, 0.0101] | +0.0066 [0.0037, 0.0094] | – | – |
| Twin Cities | purpose, 2 groups (primary) | +0.0041 [0.0013, 0.0068] | +0.0040 [0.0010, 0.0068] | +0.0043 [0.0012, 0.0070] | +0.0043 [0.0011, 0.0070] |
| Twin Cities | age <35/35–64/65+ (primary) | −0.0021 [−0.0048, 0.0005] | −0.0006 [−0.0039, 0.0029] | −0.0023 [−0.0052, 0.0004] | −0.0003 [−0.0044, 0.0037] |
| Twin Cities | time of day (secondary) | +0.0010 [0.0001, 0.0019] | +0.0010 [−0.0001, 0.0020] | +0.0008 [−0.0002, 0.0017] | +0.0007 [−0.0004, 0.0017] |
| Twin Cities | purpose, 3 groups (expl.) | +0.0056 [0.0024, 0.0086] | +0.0051 [0.0020, 0.0082] | – | – |
| Twin Cities | gender (expl.) | +0.0027 [0.0007, 0.0050] | +0.0034 [0.0013, 0.0057] | – | – |
| Twin Cities | income, 3 groups (expl.) | +0.0013 [−0.0016, 0.0042] | +0.0026 [−0.0009, 0.0063] | – | – |

No multiplicity correction; only purpose and time (Concepción) and purpose (Twin Cities) are clearly positive. Age (primary in TC) is null; with its 10–12 extra parameters the out-of-sample change is slightly negative in M1.

### Scale comparison with the impedance effect (same models, same test trips)
| | PI − SPpen, pooled | PI − SPpen, segment-specific (purpose) | K1 (E2/E2B nested, quoted) |
|---|---|---|---|
| Concepción M2 (common A) | +0.030 [0.013, 0.045] | +0.030 [0.012, 0.044] | +0.030 |
| Concepción M1 (per-mode A) | +0.011 [−0.007, 0.026] | +0.011 [−0.007, 0.026] | |
| Twin Cities M2 (common A) | +0.032 [0.024, 0.040] | +0.032 [0.023, 0.040] | +0.032 |
| Twin Cities M1 (per-mode A) | −0.003 [−0.009, 0.002] | −0.003 [−0.009, 0.002] | |

The K1 gain is reproduced in the common-A model; with per-mode A the PI advantage disappears (as in E2/E2B, K2''). Heterogeneity leaves the PI − SPpen gap unchanged (also for time of day; see `res_e8a.json`).

### Fitted parameters (PI, M2, per segment; β in 1/km-equivalent units of each mode's impedance; constants relative to walk)
| City / segment | n test | β walk | β bike | β car | const bike | const car | gain in segment |
|---|---|---|---|---|---|---|---|
| Conc work/study | 2309 | 0.201 | 0.334 | 0.052 | −3.96 | −2.68 | +0.0122 |
| Conc other | 6894 | 0.217 | 0.388 | 0.056 | −4.50 | −3.04 | +0.0004 |
| Conc AM peak | 2346 | 0.215 | 0.363 | 0.061 | −4.30 | −2.57 | +0.0109 |
| Conc PM peak | 1962 | 0.222 | 0.404 | 0.047 | −4.27 | −3.16 | +0.0123 |
| Conc off-peak | 4895 | 0.210 | 0.355 | 0.055 | −4.46 | −3.07 | −0.0004 |
| TC work/study | 2858 | 0.181 | 0.103 | 0.114 | −4.41 | −1.76 | +0.0073 |
| TC other | 20828 | 0.183 | 0.134 | 0.154 | −4.35 | −1.30 | +0.0036 |
| TC age <35 / 35–64 / 65+ | 9228 / 10999 / 3459 | 0.188 / 0.177 / 0.187 | 0.131 / 0.121 / 0.170 | 0.141 / 0.148 / 0.164 | −4.56 / −4.33 / −3.89 | −1.70 / −1.29 / −0.82 | +0.0009 / −0.0023 / +0.0008 |

Full tables for every model are in `res_e8a.json`. Work/study trips in both cities have a smaller car β and a lower car constant, i.e. more car-averse constants and flatter distance decay; the effects are modest. In Concepción the gain concentrates in the commute segments (work/study and the two peaks); off-peak and "other" gain nothing.

## B) θ by purpose, single mode (work/study vs other), PI impedance
θ grid 2^−6 … 2^10 (half octaves; **integer octaves for Twin Cities walking** to limit runtime), β grid 1e-3 … 100 (61 values), same cells, split, network and destination model as `barrido/eod_sweep.py` (Concepción) and E2B (TC). Train trips: Concepción walk 946 work/study + 3374 other; car 1316 + 3264; TC walk 259 + 2327. Selection on training likelihood; flat range = 95% likelihood-ratio band of the θ profile (β profiled).

| Case | Segment | best θ (train) | LR 95% band | β at best | grid edge? |
|---|---|---|---|---|---|
| Concepción walk | pooled | 0.177 | 0.125–0.25 | 0.083 | no |
| | work/study | 0.0156 | 0.0156–0.177 | 0.018 | **θ lower edge** |
| | other | 0.088 | 0.044–0.125 | 0.056 | no |
| Concepción car | pooled | 0.0156 | 0.0156–0.022 | 0.005 | **θ lower edge** |
| | work/study | 0.044 | 0.031–0.5 | 0.008 | no |
| | other | 0.0156 | 0.0156–32 | 0.005 | **θ lower edge** |
| Twin Cities walk | pooled | 0.0156 | 0.0156 only | 0.012 | **θ lower edge** |
| | work/study | 0.0156 | 0.0156–1 | 0.010 | **θ lower edge** |
| | other | 0.0156 | 0.0156 only | 0.012 | **θ lower edge** |

Out of sample (test log-lik per trip, paired household bootstrap on test households):
| Case | (iii) seg. θ − (ii) common θ, seg. β and A_d | (iii) − (i) pooled | (ii) − (i) |
|---|---|---|---|
| Concepción walk | +0.0045 [0.0005, 0.0101] | +0.006 [−0.021, 0.030] | +0.002 [−0.027, 0.027] |
| Concepción car | −0.0001 [−0.0018, 0.0015] | +0.076 [0.058, 0.094] | +0.076 [0.058, 0.094] |
| Twin Cities walk | 0 (same θ selected) | −0.105 [−0.138, −0.073] | −0.105 [−0.138, −0.073] |

Reading:
- **Walk, Concepción**: the work/study profile is flat from θ = 0.016 to 0.18, while other peaks at 0.09; the hypothesis predicts the opposite order. Segment-specific θ gives a borderline gain (+0.0045, CI barely above 0) over a common θ with segment-specific β and A_d, but the work/study optimum is at the grid edge and the profiles are bumpy (grid noise), so I would not interpret this as a purpose difference in θ.
- **Car, Concepción**: no purpose difference in θ (gain −0.0001); profiles are flat or noisy over decades (the "other" band spans 0.016–32). The large (iii)−(i) and (ii)−(i) gains (+0.076) are due to segment-specific A_d and β (work destinations differ from other destinations), not to θ. "Car behaves like the shortest path" cannot be tested: θ is not identified for car, consistent with BARRIDO (flat from θ≈0.003 to 16).
- **Twin Cities walk**: all best θ at the lower edge and the test profiles decrease monotonically with θ. Splitting the 2586 training trips into segment-specific A_d over 1516 block groups overfits strongly (train ll ≈ −2.9 vs test ≈ −3.7), hence segmented models lose 0.105 out of sample. This comparison is dominated by the A_d estimation noise, not by θ, and is uninformative about θ heterogeneity (work/study has only 259 training trips).
- θ and β lie on a ridge (low θ: only γ = β/θ matters), so θ differences between purposes cannot be separated from β differences with these data.

## Caveats
- The θ grid edge (2^−6) is reached in 6 of 9 cases; I did not extend the grid (extension to 2^−12 with β = θγ was done in BARRIDO for the pooled data and showed no identification).
- In B, A_d is segment-specific, so (ii)−(i) mixes β and A_d heterogeneity; the clean θ effect is (iii)−(ii). A test with pooled A_d (θ_s only) was not run.
- Part A keeps A shared across segments as pre-specified; segment-specific A would be a larger model.
- Concepción has no person attributes in the parquet; age/gender/income exist only for the TBI. TBI purpose is the destination purpose category; Concepción purpose codes 1–4 (SECTRA dictionary) = work/study.
- No multiplicity correction. The IPF in B uses 200 sweeps (as the sweep) and the profiles show small non-monotone wiggles from grid and convergence noise at low θ.
- No git commands were used; files only.
