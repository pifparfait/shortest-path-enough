# E2N — K1_joint in New York (NYMTC RHTS 2010/11), protocol

Written 2026-11-13 after the frozen prediction (`../redundancy/NYC_PREDICTION.md`, cc89f12, unchanged). Seen before writing: file headers, the data manual, and trip counts per mode and unit (below). No model has been run.

**Same as E2C (Seattle)** (`../seattle/E2C_PROTOCOLO.md`, itself E2B + Amendment 1): nested model, rivals SP / SP-pen / PI, grids, 50/50 household split (seed 2015), 1,000-origin-zone bootstrap (seed 0), b2 amendment included. Code `run_eod_e2n.py` is a copy of `run_eod_e2c.py` changing only data, units, projection and bbox.

## Data adaptations
- Survey: `LINKED_Public.csv` (143,925 linked trips). A linked trip with a single mode code is the single-stage analogue (transit-with-access trips have their own `LTMODE_AGG` codes and are excluded).
- Modes (`LTMODE_AGG`): walk 8.1; bike 8.2; car 1 (SOV), 2.1 (HOV driver), 2.2 (HOV passenger). Everything else out (transit, school bus, taxi, other).
- Zones: 2010 census tracts (`OTRACT`/`DTRACT`, 2010 as per the manual), point = TIGER 2010 internal point (`tl_2010_36_tract10`). No survey weights.
- Units: Manhattan (36061), Brooklyn (36047), NYC = Bronx 36005 + Brooklyn + Manhattan + Queens 36081. Origin and destination both in the unit; same-tract trips dropped. **Deviation from the R3 unit:** Staten Island (36085) is excluded from NYC whole, because it is not connected to the main walk network.
- Trips after filters: Manhattan walk 4,370 / bike 213 / car 610 (285 tracts, 1,670 households); Brooklyn 1,915 / 132 / 1,928 (643 tracts, 861 hh); NYC 8,280 / 452 / 7,616 (1,825 tracts, 3,850 hh).
- Networks: Geofabrik NY (2026 snapshot) built by `red_tc.construir`, bbox = zone bbox ± 0.02° lng / 0.015° lat (≈ 1.7 km; Seattle used ≈ 5 km — smaller here to keep Manhattan from carrying NJ/Queens), projection centred on the unit.
- Caveats: bike counts are small (213 / 132 / 452) so b2 and the bike part of the joint model are noisy; K1_joint walk is read on walk test trips only (as in E2C). 2010/11 survey vs 2026 OSM.

## Outcome and test
K1_joint(walk) = `K1 [a pie test trips only]` = nested PI − nested SP-pen, per test trip, with the bootstrap CI. Compared against the bar in `NYC_PREDICTION.md`: **> +0.103** (and > 0) for Manhattan, Brooklyn and NYC. Pass/fail on the point estimate; CI reported alongside. The prediction file is not edited.
