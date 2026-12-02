# Audit: Concepción walking K1 and long trips (nested PI − nested SPpen, joint model)

Code: `audit_gt5km.py` (refits nested PI and SPpen with the stage-1 choices stored in `e2_stage1.pkl`, per-pair log-probs cached in `audit_cache.npz`) and `audit_gt5km_analysis.py` (tables; results in `audit_gt5km_results.json`). The per-trip arrays were not stored, so both nested models were refit (fit LL: PI −5.7319, SPpen −5.7498).
**Check:** walking-only K1 recomputed here = +0.036133 [0.0126, 0.0551], identical to the published `res_eod_e2.json` value (+0.036133 [0.0126, 0.0551]). Same 1,000 bootstrap draws over origin cells.
Distance = shortest-path km on the walking graph (`e2_a_pie_sp_None.npy`, the E7 definition). 4,097 held-out walking trips (E7 reports 4,233 and 183 trips >5 km; here 148 are >5 km: E7 used another graph/refit, so band counts differ).

## 1. Held-out walking trips by distance band
| band (km) | n | mean LL PI | mean LL SPpen | K1 in band [CI95] | share of total K1 sum |
|---|---|---|---|---|---|
| 0–1 | 2,674 | −3.873 | −3.929 | +0.056 [+0.044, +0.068] | +101% |
| 1–2 | 1,009 | −5.134 | −5.264 | +0.130 [+0.107, +0.153] | +89% |
| 2–3 | 173 | −6.575 | −6.664 | +0.088 [+0.045, +0.136] | +10% |
| 3–5 | 93 | −8.610 | −8.614 | +0.004 [−0.183, +0.192] | +0.2% |
| >5 | 148 | −10.375 | −9.376 | **−0.999 [−1.48, −0.61]** | **−100%** |

The long trips do not create the walking gain here: they reduce it (PI is worse than SPpen on the >5 km trips). The shares add to 100% because the >5 km trips subtract what the short bands add.

## Long trips (>3 km: 241 trips; >5 km: 148 trips, 87 origin cells, 57 households)
| | >3 km | >5 km |
|---|---|---|
| reported duration missing | 0 | 0 |
| implied speed >7 km/h (SP km) | 205 (85%) | 143 (97%) |
| implied speed <1 km/h | 1 | 0 |
| implied speed >7 km/h (reported EOD km) | 163 | 107 |
| speed quantiles 5/25/50/75/95% (km/h, SP km) | 4.2 / 14.3 / 32.6 / 67.9 / 179 | 9.3 / 24.0 / 55.5 / 88.0 / 289 |
| median SP km / reported EOD km | 1.29 | 1.37 |
| top purposes (EOD code: n) | 7: 113, 1: 29, 11: 25, 3: 21, 6: 13 | 7: 71, 1: 16, 3: 15, 11: 10, 6: 8 |
| departure hour 10/50/90% | 8.0 / 15.0 / 19.7 | 8.2 / 14.9 / 20.0 |
| person has other legs that day / only leg | 219 / 22 | 138 / 10 |

Nearly all long "walking" trips are physically implausible (median 33–56 km/h), so their mode label or reported distance/duration is suspect (e.g. mislabelled motorized or multi-leg trips). The reported EOD distance is also much shorter than the walking-graph distance (ratio 1.3–1.4), so part of the implausibility is graph detour/zone-centroid effects.

## 2. K1 (walking, PI − SPpen, per trip) on subsets
| subset | n | K1 [CI95] |
|---|---|---|
| all test walking trips | 4,097 | +0.036 [+0.013, +0.055] |
| excluding implausible speed (>7 or <1 km/h by SP km) | 3,111 | +0.074 [+0.062, +0.086] |
| same, also excluding missing duration (none missing) | 3,111 | +0.074 [+0.062, +0.086] |
| only trips ≤3 km | 3,856 | +0.077 [+0.065, +0.088] |

Caveat: the speed filter drops 986 trips, many of them short ones whose reported minutes (integer, median 10) round to implausible speeds, so it is a blunt filter; the ≤3 km subset is the cleaner comparison.

## Conclusion
1. The walking K1 reproduces exactly (+0.036), but the premise that it comes from the >5 km trips is not supported in this joint-model audit: those 148 trips have K1 = −1.0 per trip, and the gain sits in the 0–3 km bands (consistent across 2,674 + 1,009 + 173 trips).
2. Dropping the long trips (or the implausible-speed ones) doubles K1 to ≈ +0.075 with a tighter CI, so the published +0.036 is conservative with respect to them. The long-trip pattern in E7 (large PI gain >3 km) refers to different rivals (SP+log-degree / SP+per-intersection) and a different graph, so it does not carry over to SPpen.
3. >3 km "walking" trips are mostly mislabelled or mis-measured (85% faster than 7 km/h); a data-quality filter on them is advisable, and K1 for ≤3 km is the robust headline.
