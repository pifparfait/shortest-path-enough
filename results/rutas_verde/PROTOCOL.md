# Green-and-blue detours on real GPS routes: protocol (written before any result)

**Question.** When a person walks or cycles along the street network, do they accept a detour from the
shortest path in order to pass next to green areas, rivers or the coast? This replaces the route-choice
part of E6 (`../verde/E6_PROTOCOL.md`) with a direct revealed-preference design on whole routes.

Nothing below was run before this file was committed. Choices made after seeing results are listed in
the "Amendments" section at the end, each with its date.

## 0. Data and network

* GPS traces: `../rutas/data/gps_boston` (bike, ~1,296 routes in R2), `../rutas/data/gps_concepcion`
  (bike ~196, walking ~35 routes in R2). Public OSM traces.
* Networks: Boston bike = `osm_network.load_osm` on the Bluebikes OSM extract; Concepción bike and walking
  = `red_concepcion.construir` (Geofabrik shapefile). Same as R2.
* Map matching and cutting: `r2_gps.leer_trazas`, `cortar`, `emparejar` unchanged (nearest node within
  25 m, 60 s / 200 m break rules, speed window per mode, backtracks removed). A *trip* is one matched route
  with >= 11 nodes. Origin and destination = first and last node.
* Parallel directed edges between the same two nodes are collapsed to the shortest one.

## 1. Trip filters

1. Drop routes shorter than 500 m (not reported).
2. **Loop**: straight-line O–D distance < 250 m.
3. **Sinuous**: observed length / shortest-path length > 2.
4. Loops and sinuous traces form the **recreation-like** sample. Everything else is the **commute-type**
   sample, which carries all headline results. Recreation-like traces are analysed separately with the
   same Test A (loops have a degenerate shortest path, so only the sinuous ones enter Test A there; loops
   are counted and reported).
5. Boston only: a trip is a **Charles corridor** trip if at least 50% of its observed length is within
   100 m of an OSM water polygon or waterway named "Charles River" (this includes the Esplanade lagoons
   area only if tagged so; no manual edits). Boston is analysed (a) with all commute-type trips and
   (b) excluding Charles-corridor trips. **(b) is the specification that must hold for any claim about
   Boston**, because the Esplanade is the strongest recreation confound.

## 2. Exposure

Layers (OSM; trees not used):

* **green**: leisure = park, garden, nature_reserve; landuse = forest, grass, meadow, village_green,
  recreation_ground; natural = wood, grassland (the `green.py` definition) — polygons, including
  multipolygon relations.
* **water**: natural = water polygons, waterway = riverbank polygons, and waterway = river, stream, canal
  lines (lines are used as lines).
* **coast**: natural = coastline lines.
* **blue** = water ∪ coast. **any** = green ∪ blue.

Concepción: Geofabrik shapefiles `landuse_a`, `natural_a`, `pois_a` (green), `water_a`, `waterways`
(water). The free shapefile has no coastline layer; the Pacific coast and Biobío mouth appear only where
tagged as `water_a`. This is a limitation, not corrected.

Per directed edge, sample points every 10 m; a point is *exposed* if it is within *r* of the layer. Edge
exposure in km = edge length × share of exposed points. Route exposure E = sum over its edges (km); share
= E / length. Main radius r = 50 m; sensitivity r = 25 and 100 m. Implementation: 5 m raster of the layer
with a Euclidean distance transform; used identically for the real layer and for shifted placebo layers.

## 3. Test A: conditional logit on whole routes

**Choice set per trip** (exposure-blind generators only; no green or water enters any cost used to build
alternatives): the observed route; the shortest path by length; up to 5 route-penalty alternatives
(edges of all routes found so far multiplied by 1.5 per use, iterated); up to 6 random-cost near routes
(edge cost = length × lognormal(0, 0.4) draw). Duplicates removed. Seeded.

**Utility** of route k in trip i:

    V = b_len·len_km + γ·E_km + δ·(road-type controls) + ψ·ln PS

* len_km: route length. `γ/|b_len|` = extra length accepted per unit of exposure.
* PS: path-size factor (Ben-Akiva & Bierlaire) computed within the choice set; entered with a free
  coefficient in all models, to absorb overlap among generated alternatives.
* Road-type controls = km on cycleway, arterial, pedestrian, contraflow (the types of `r2_gps`; walking
  has arterial/pedestrian only), plus **number of intersections passed**, **number of arterial crossings**
  (interior nodes where a non-arterial in-edge and out-edge meet at a node touching an arterial) and
  **number of turns > 45°**.

**Models.**

* M0: length + ln PS (no controls, no exposure).
* M1: length + ln PS + exposure (**γ without road-type control**).
* **Fair rival R**: length + ln PS + road-type controls + intersections + crossings + turns (no exposure).
* M2: R + exposure (**γ with road-type control; primary**).

Exposure variable for the headline: **any**, metres of route within 50 m of green ∪ water ∪ coast, entered
in km. Secondary: green alone, blue alone, shares instead of km, radii 25 m and 100 m.

**Reported:** γ with 95% CI, `100·γ/|b_len|` (extra metres of route accepted per additional 100 m of
exposure), LR statistic and ΔLL per trip of M2 vs R with bootstrap CI, and 5-fold cross-validated ΔLL
(folds by GPX file). Bootstrap: 500 resamples of trips (percentile CI); sensitivity: resample by GPX file
(rider/session clusters).

## 4. Test B: do people detour when green is cheaply available?

Candidate trips: commute-type trips whose shortest path has exposure share (any, 50 m) below **0.2**.
For each, **available gain** G_X = max over green-seeking routes of (E_alt − E_sp) in km, restricted to
routes with length <= (1+X)·len_sp, X = 10% and 20%. Green-seeking routes are shortest paths under cost =
length × exp(−λ·exposure fraction of the edge) for λ ∈ {0.5, 1, 2, 4}; the shortest path itself is a
candidate (gain 0). Trips with G_X = 0 are kept (they identify the slope), and are also shown as a
separate bar.

Outcome: observed detour d = len_obs/len_sp − 1 (sinuous > 2 already removed). Regression (OLS,
cluster-robust SE by GPX file):

    d = a + b·G_X + c1·ln(len_sp) + c2·(cycleway share of SP) + c3·(arterial share of SP)
          + c4·(cycleway km gained in the green-seeking route) + e

Second outcome: observed exposure gain (E_obs − E_sp) on G_X (take-up slope: fraction of the available gain
actually taken). A positive and significant b (resp. take-up slope) *and* beating the placebos below is
required.

## 5. Placebos (a result is not called a finding unless it beats them)

1. **Shifted layer**: all layers displaced together by a random vector (distance uniform 2–5 km, uniform
   direction), shapes kept, 200 repetitions for Test A (full refit of M2 with recomputed exposure on the
   same choice sets), 100 for Test B (full recomputation of green-seeking routes). Report the percentile
   of the real γ (resp. b) in the placebo distribution. Shifted edges falling outside the raster get
   exposure 0.
2. **Random same-length route**: each route's exposure is replaced by that of a random route of another trip
   (same city and mode) with length within ±5% (ties broken at random); 200 repetitions for Test A. For
   Test B, G_X is permuted among trips in length-decile bins (1,000 permutations).

**Decision rule.** A headline *finding* for a city-mode requires all of: (i) γ > 0 with road-type controls
and bootstrap CI excluding 0; (ii) real γ above the 95th percentile of both placebo distributions (rank
>= 190/200); (iii) M2 improves on the fair rival R (bootstrap CI of ΔLL per trip excluding 0); (iv) for
Boston, (i)–(iii) hold in the excluding-Charles specification; (v) sign preserved at 25 m and 100 m. Test B
is supporting evidence, reported even if A fails. Otherwise the verdict is "no evidence" (or
"inconclusive" when the CI is wide).

## 6. Caveats fixed in advance (to be stated in RESULTS.md)

* Bikeways run along rivers and parks: exposure and cycleway are confounded; the road-type controls only
  partly absorb this.
* Public OSM traces over-represent recreational and sports rides; commute-type filtering is a proxy.
* Walking in Concepción has about 35 routes: inconclusive whatever the estimate.
* No street-tree layer; Concepción has no coastline layer.
* Map matching is node-level (25 m), so observed routes are noisier than generated ones; PS and the
  turns control only partly absorb this.
* Alternatives are not what each person considered; results are conditional on the generator.

## 7. Files

`build.py` (routes, edge exposure rasters, choice sets, features → `data_*.npz`), `testA.py`, `testB.py`,
`placebos.py`, `figures.py`, `RESULTS.md`. English labels on all figures.

## Amendments

* A1 (before any run, in `build.py`): alternatives longer than 2.5x the shortest path are dropped from the choice set.
* A2 (bug fix, no design change): trip ids were remapped to dense ranks in `common.py`; the NPZ is loaded eagerly so forked workers do not share a file handle.
* A3 (post hoc, exploratory, labelled as such in RESULTS.md): Test B for Concepción bike re-run with the low-exposure threshold at 0.35 and 0.5 because 0.2 left 27 candidates (< 30 minimum, so not estimated); leave-one-file-out for walking.
* Note: Charles-corridor trips have high shortest-path exposure, so none is a Test B candidate; the "excl. Charles" Test B equals the full one.
