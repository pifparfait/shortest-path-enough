# E8 protocol: preference heterogeneity by person/trip type in the travel surveys

Fixed on 2026-11-11 17:09 EST (system clock was 17:08 when the file was written), **before any E8 estimation** (only the data schemas and the E2/E2B code were read).
No E2/E2B result is re-estimated here, except the pooled benchmark refits needed as the baseline (see "Validation").

## Common set-up (reused unchanged from E2 / E2B)
- Concepción: `gran_concepcion/run_eod_e2.prep()` (H3 r9 cells, intra-cell trips dropped, 50/50 household split with seed 2015), impedance matrices `gran_concepcion/data/e2_*.npy` (PI: walk θ=1, bike θ=32, car θ=1; SPpen: walk log-degree λ=2 from Amendment 1 = `e2am1_a_pie_sp_logdeg_2.0.npy`, bike step 0.02, car step 1.28).
- Twin Cities: `twin_cities/run_eod_e2b.prep()` (block groups, TBI 2023, same split), matrices `twin_cities/data/e2b_*.npy` (PI: walk θ=1, bike 4, car 4; SPpen: step 5.12 / 0.08 / 0.32).
- Test metric: held-out joint (destination, mode) log-likelihood per trip. Uncertainty: 95% percentile CI of a **bootstrap over test households** (1000 resamples, seed 0), paired between models.

## A) Segment-specific parameters
Joint MNL over (destination d, mode m) given origin o and segment s:
`log P_s(d,m|o) = log A + asc_{s,m} − β_{s,m}·C_m(o,d) − log Z_{s,o}`, destination o excluded.
- **M1 "per-mode attractiveness"**: `A = A_{d,m}` (best TC model; b2 of E2/E2B). A_{d,m} fitted so that predicted arrivals per (d,m) equal observed training arrivals (+0.5 pseudo-count, as E2).
- **M2 "common attractiveness"**: `A = A_d` (Concepción's best model; MNL with common A_d, mu=1). Same fixed point on arrivals per d.
- **Pooled**: one β_m per mode, a single segment (M1: no constants, A_{d,m} absorbs them; M2: asc_bike, asc_car).
- **Segment-specific**: β_{s,m} and asc_{s,m} free per segment (M1: asc fixed to 0 in the reference segment, which is identified by A_{d,m}; M2: walk=0). **A stays shared** across segments (fit to the pooled arrivals).
- Fit: alternating fixed point on A (300 sweeps first, 100 afterwards) and L-BFGS-B on (β, asc) with analytic gradients; β ∈ [1e-6, 10]; ≤300 outer iterations, tolerance 1e-8 per training trip. Start: pooled E2/E2B betas. Any fit that hits the iteration cap or sits at a bound is flagged in the results.
- **Gain** = test ll/trip(segment) − test ll/trip(pooled) on the same test trips, 95% CI by household bootstrap. Also reported: number of free parameters, and the per-segment fitted β_m (+ asc) of the segment model.
- Impedances: PI and SPpen for the primary segmentations; exploratory ones PI only. Comparison of scales: heterogeneity gain with each impedance vs the PI − SPpen gain **in the same model** (own pooled fits, same bootstrap) and vs the K1 values from E2/E2B (+0.030 Concepción, +0.032 Twin Cities, nested model; quoted, not recomputed).

Segmentations (primary = first, decided now; others secondary/exploratory, no multiplicity correction):
| City | Segmentation | Definition | Status |
|---|---|---|---|
| Concepción | purpose2 | Work/study = `Proposito` codes 1–4 (al trabajo, por trabajo, al estudio, por estudio; codes from the SECTRA Access dictionary) vs all others | primary |
| Concepción | time | departure `HoraSalida`×24: AM peak [7,10), PM peak [17,20), off-peak | primary |
| Concepción | purpose3 | work/study (1–4) / return home (7) / other | exploratory, PI only |
| Twin Cities | purpose2 | Work/study = `d_purpose_category` ∈ {Work, Work related, School, School related} vs rest | primary |
| Twin Cities | age | person age <35, 35–64, 65+ (`4_person.csv`, age brackets: <35 = under 5…25–34; 65+ = 65–74, 75+); trips of persons with missing age dropped (pooled refit on the same subset) | primary |
| Twin Cities | time | `depart_hour` as above | secondary |
| Twin Cities | purpose3 | work/study / Home / other | exploratory, PI only |
| Twin Cities | gender | Female vs Male (others/missing dropped, pooled refit on the subset) | exploratory, PI only |
| Twin Cities | income | household `income_broad`: <$50K (<$25K, $25–50K), $50–100K, $100K+; undisclosed dropped | exploratory, PI only |

Concepción has no person attributes in the parquet; age/gender/income are not used there.

## B) θ by purpose, one mode (walk; car if cheap)
- Single-mode destination model exactly as `barrido/eod_sweep.py`: cells and household split from `run_eod.preparar(mode)` (mode-specific H3 resolution, seed 2015), stable PI `rsp_stable.log_zh_stable`, `C = −log Z/θ`, destination-constrained model with A_d fixed point (200 IPF sweeps, +0.5 pseudo-count), β grid `geomspace(1e-3, 100, 61)`.
- θ grid **2^k, k = −6, −5.5, …, 10** (33 values, half octaves).
- Segments: work/study vs other (same code mapping as A). Models fit separately per segment (θ_s, β_s, A_{d,s}); β profiled on the training likelihood at every θ; θ selected by the training likelihood (profile maximum). Flat range = θ values with training log-lik within 1.92/n_train per trip of the maximum (95% likelihood-ratio interval on the θ profile, other parameters profiled).
- Out-of-sample comparison on test trips, paired household bootstrap: (i) pooled: one θ, β, A for all trips; (ii) common θ, segment-specific β and A_d (θ chosen by summed training ll); (iii) segment-specific θ_s, β_s, A_{d,s}. Reported: (iii)−(ii) is the pure effect of letting θ differ by purpose; (iii)−(i) the total.
- Hypothesis to check: non-work trips have lower θ (more weight on alternatives) than work trips; car behaves like the shortest path regardless of purpose (θ at the upper end of the grid, no purpose difference).
- Edge handling: best θ or β on a grid edge is flagged. Twin Cities walk is run only if its runtime is acceptable (E2B needed ~30 min for 9 θ); otherwise a coarser θ grid (integer octaves) is used and said so.

## Validation
The pooled fits must reproduce the E2/E2B held-out values: Concepción PI/b2 −6.1810, PI/mnl −6.1538, SPpen/b2 −6.1923, SPpen/mnl −6.1840; Twin Cities PI/b2 −6.1734, PI/mnl −6.2180. Differences > 0.002 are reported.
