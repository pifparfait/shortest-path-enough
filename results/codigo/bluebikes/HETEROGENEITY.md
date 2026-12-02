# Rider groups and where the gain comes from (Bluebikes, July → August 2026)

Code: `heterogeneity.py`, figure `figura_heterogeneity.py` → `heterogeneity.png`. Results: `res_heterogeneity.json`.
Stable F, same OSM network, multiplier grid and β grid as `robustness.py`. A_d is always re-fitted on the group's trips.

## 1. Do rider groups need their own preferences?
Gain on the group's test trips of parameters fitted on that group over parameters fitted on all trips (95 % CI, origin stations):

| Group (test trips) | SP + type | SP + log-degree + type | PI + type | β group / pooled (PI) |
| --- | --- | --- | --- | --- |
| member (252 861) | −0.0001 [−0.0016, +0.0016] | +0.0017 [−0.0003, +0.0035] | +0.0018 [−0.0002, +0.0036] | 0.63 / 0.63 |
| casual (117 786) | +0.0263 [+0.0184, +0.0339] | +0.0152 [+0.0111, +0.0194] | +0.0152 [+0.0110, +0.0193] | 0.52 / 0.63 |
| classic bike (252 115) | +0.0017 [−0.0000, +0.0034] | +0.0040 [+0.0020, +0.0061] | +0.0041 [+0.0021, +0.0060] | 0.63 / 0.63 |
| electric bike (118 532) | +0.0390 [+0.0318, +0.0465] | +0.0268 [+0.0208, +0.0328] | +0.0266 [+0.0205, +0.0326] | 0.43 / 0.63 |

Casual riders and e-bike riders are clearly less distance-sensitive (lower β), and a group-specific model predicts their
destinations 3–8 times better than the PI-vs-SP gains. Road-type multipliers come out the same for all groups (coarse grid).
Within every group PI and the penalised SP stay tied (|gain| ≤ 0.0001); PI − plain SP is +0.0025 to +0.0031.

## 2. Where the pooled PI gain comes from
PI + type vs SP + type: it loses on short trips (−0.047 per trip under 1 km) and wins on long ones (+0.14 to +0.18 over
5 km), crossing the river or not. Against the penalised SP the difference is ≈ 0 in every band. The crossing penalty
changes the shape of distance decay (lower β, cost growing with the number of intersections), not river crossings.
