# Redundancy — New York City protocol (walk)

Written 2026-11-13, committed **before** any New York redundancy number is computed and before any NYMTC trip data are downloaded or opened.
Extends `REDUNDANCY_PROTOCOL.md` (same R1–R3 definitions); no choice model is run here.

## Purpose
Test whether K1 (PI − SP-pen) grows with walk redundancy R3 in very walkable cities. Survey chosen for the later K1 run:
NYMTC 2010/11 Regional Household Travel Survey (public, trip file ≈ 90,764 trips, census tract + county). **Not downloaded, not opened.**

## Units
Defined by US Census cartographic county boundaries (cb_2023_us_county_500k, FIPS state 36):
- **NYC whole**: New York 061, Kings 047, Queens 081, Bronx 005, Richmond 085.
- **Manhattan**: New York County (061). **Brooklyn**: Kings County (047). Optional: Queens (081), Bronx (005).

## Network
- Source: Geofabrik New York state extract (`new-york-latest-free.shp.zip`, gis_osm_roads_free_1), snapshot of download day (2026, declared limitation vs. 2010/11 survey).
- Built with the frozen `red_tc.construir` (mode "a pie"), same as Twin Cities / Seattle / Massachusetts.
- Roads are read by the unit's bbox and kept if their geometry intersects the county polygon (union for NYC). Largest strongly connected component.
- Projection origin: unit centroid (only used for km conversion).
- Fallback (not planned): osmnx graph; if ever used, ranking only, no cross-city comparison.

## Measures (identical to REDUNDANCY_PROTOCOL.md)
R1 meshedness α and dead-end share; R2 median circuity; **R3 (primary)** = share of pairs with edge-disjoint alternative L2/L1 ≤ 1.10.
Seed 2015, 400 pairs, Euclidean 0.5–5 km, tolerance 1.10.
**Only code change**: `redundancy.measures` gets an optional node mask; origin and destination of every sampled pair must both lie inside the unit polygon
(pairs crossing a county line are excluded for the borough units). With mask = None the function is byte-identical in behaviour to the version that produced
the existing city results. Shortest paths themselves are not forced to stay inside the polygon (roads are pre-filtered to those touching it).

## Outputs
`res_redundancy_NYC_<unit>.json` (aggregates only), then `NYC_PREDICTION.md` frozen before any NYMTC file is touched.
