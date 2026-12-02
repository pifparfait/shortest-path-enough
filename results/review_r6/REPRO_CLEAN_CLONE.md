# Reproduction from a clean clone (Concepción) and F_opt for bike and car

Fresh clone of this repository; local survey data via `EOD_ROOT`; no stored matrices or stage-1 caches. Steps run: `run_eod_e2.py` (stage 1 and 2, about 55 min on 14 cores), `run_eod_e2_am1.py` (amended rival), `barrido/refit_clean.py conc strict` (19 min), `barrido/us_walk_spmode.py conc strict` (about 40 min), `review_r6/r6_fopt_bc.py conc strict`.

Only change to existing code: `leer_vias` in `red_concepcion.py` and `red_tc.py` falls back to a pure-Python shapefile reader when `pyogrio` is not installed (same envelope-intersects-bbox filter).

## Concepción, cleaned (strict rule): paper against reproduction

| Quantity | Paper | Reproduced |
|---|---|---|
| K1 cleaned, all trips | +0.018 | +0.0175 [0.011, 0.024] |
| K1 walk / bike / car | +0.015 / +0.020 / +0.019 | +0.0152 / +0.0197 / +0.0189 |
| Table 2 panel A: PI − plain SP, all / walk / bike / car | +0.014 / +0.011 / −0.001 / +0.016 | +0.0137 / +0.0112 / −0.0011 / +0.0164 (difference 0.0000 at four decimals) |
| Panel A: penalised − plain SP; K1 | −0.005; +0.018 | −0.0046; +0.0182 |
| Panel B: PI − plain SP, all / walk / bike / car | +0.001 / −0.000 / −0.001 / +0.002 | +0.0010 / −0.0005 / −0.0008 / +0.0020 |
| Panel B: penalised − plain SP; K1 | +0.001; −0.000 | +0.0010; −0.0000 |

Files: `results/barrido/res_refit_clean_conc_strict.json` (this file was not in the repository before), `results/barrido/us_walk_spmode_conc_strict_reproduced_clean_clone.json`.

## Twin Cities and Seattle (strict rule), added after the Concepción run

Same procedure from a clean clone: `twin_cities/run_eod_e2b.py` or `seattle/run_eod_e2c.py` (stage 1 and 2; about 1 h 50 min for Twin Cities and about 1 h for Seattle on 14 cores, with the prepared survey parquet files and the OSM roads shapefile supplied locally), `barrido/refit_clean.py <city> strict` (Twin Cities about 35 min, Seattle about 16 min), `barrido/us_walk_spmode.py <city> strict`. Walking trips dropped in the clean clone: 942 fit and 934 test (Twin Cities), 3,996 and 4,128 (Seattle), as in the paper. Selected parameters (rival and PI, every mode) are identical to the stored ones.

| Quantity | Paper | Reproduced | Difference |
|---|---|---|---|
| Twin Cities K1 cleaned, all trips | +0.022 | +0.0224 | 0.0000 against stored file |
| Twin Cities panel A: PI − plain SP (all / walk / bike / car) | +0.005 / −0.052 / −0.133 / +0.014 | +0.005 / −0.052 / −0.133 / +0.014 | 0 |
| Twin Cities panel A: penalised − plain SP; K1 | −0.061; +0.066 | −0.061; +0.066 | 0 |
| Twin Cities panel B: PI − plain SP (all / walk / bike / car) | +0.000 / −0.036 / −0.008 / +0.004 | +0.000 / −0.036 / −0.008 / +0.004 | 0 |
| Twin Cities panel B: penalised − plain SP; K1 | −0.134; +0.134 | −0.134; +0.134 | 0 |
| Seattle K1 cleaned, all trips | +0.019 | +0.0193 | 0.0000 against stored file |
| Seattle panel A: PI − plain SP (all / walk / bike / car) | −0.002 / −0.008 / −0.102 / +0.004 | −0.002 / −0.008 / −0.102 / +0.004 | 0 |
| Seattle panel A: penalised − plain SP; K1 | +0.007; −0.008 | +0.007; −0.008 | 0 |
| Seattle panel B: PI − plain SP (all / walk / bike / car) | −0.006 / +0.001 / +0.019 / −0.009 | −0.006 / +0.001 / +0.019 / −0.009 | 0 |
| Seattle panel B: penalised − plain SP; K1 | −0.000; −0.006 | −0.000; −0.006 | 0 |

Against the stored JSON files in `results/barrido/` the largest absolute difference over the 24 contrasts per city and panel (point estimates) is 0 for both cities. Files: `res_refit_clean_{tc,seattle}_strict_reproduced_clean_clone.json` and `us_walk_spmode_{tc,seattle}_strict_reproduced_clean_clone.json` in `results/barrido/`.

## F_opt for bike and car (Concepción, panel A, theta = 32 bike, 1 car)

`r6_fopt_bc.py`; results `r6_fopt_bc_conc.json`. F_opt = c* − log p*/theta; c* equals the stored plain-SP matrices (max difference 7e-6 km for car, 0 for bike).

Specification: walking mode term plain SP; walking destination term PI (theta 256); bike and car replaced by F_opt in both terms; stage 2 refitted (warm start at the PI parameters). Held-out log-likelihood per trip, origin-zone bootstrap (1,000 draws, seed 0), 8,217 test trips. Mode part = log P(m|o), destination part = log P(d|m,o).

| Contrast | Total | Mode part | Destination part |
|---|---|---|---|
| PI − F_opt | +0.0291 [0.022, 0.037] | +0.0045 | +0.0246 |
| F_opt − plain SP | −0.0154 [−0.026, −0.005] | −0.0002 | −0.0152 |
| PI − plain SP (panel A) | +0.0137 [0.008, 0.021] | +0.0042 | +0.0094 |

By mode (joint), PI − F_opt: walk +0.0122, bike +0.0314 [0.003, 0.053], car +0.0400 [0.027, 0.053]; F_opt − plain SP: walk −0.0010, bike −0.0324 [−0.071, 0.020], car −0.0236 [−0.041, −0.005]. The destination part of the car contrast is +0.0384 for PI − F_opt and −0.0256 for F_opt − SP; for bike the mode part carries it (+0.0208 and −0.0285).

Same contrasts with the walking impedance plain SP (isolates bike and car): PI − F_opt +0.0295 [0.022, 0.037]; F_opt − plain SP −0.0167 [−0.027, −0.006]; PI − plain SP +0.0127 [0.007, 0.020].

Mean −log p*/theta (km), all origin-destination pairs / pairs weighted by held-out trips: bike (theta 32) 9.30 / 1.92; car (theta 1) 148.2 / 69.3. For comparison the mean plain-SP distance is 22.9 km (bike) and 23.4 km (car), PI − SP is +6.27 km (bike) and +51.1 km (car), and F_opt − PI is +3.03 km (bike) and +97.2 km (car); the correlation of F_opt with PI is 0.997 (bike) and 0.919 (car).
