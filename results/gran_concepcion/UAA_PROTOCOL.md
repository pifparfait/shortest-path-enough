# UAA rival: tiered network accessibility vs. the path integral — protocol

Fixed 13 November 2026, before any comparison was computed. Later changes are appended as dated amendments; nothing above is edited.

## Question

Urban Access Analyzer (UAA, CityScope, `0e9e5fb`) is a tool planners recognise. Does a destination-choice model whose impedance is UAA's tiered
network-distance logic predict walking destinations in Gran Concepción as well as the path-integral free energy (PI)? "Ties" or "wins" are both informative;
only the confidence intervals decide.

## What UAA actually computes (read from the source, `api.py`, `isochrones.py`, `routing.py`, `scoring.py`)

- `AccessibilityAnalyzer.run(distance_matrix=[400, 800, 1200])` with a plain list of distances treats every POI as one undifferentiated tier. The labels default
  to `range(n, 0, -1)`, so the access score is **3 within 400 m, 2 within 800 m, 1 within 1200 m, 0 beyond** (`unreached_access_score=0`).
- A network location gets the best tier for which **at least one** POI lies within that tier's network radius (multi-source Dijkstra, scipy CSR, metres).
  So the score is the **distance band of the nearest POI**. It is not a count of opportunities, not weighted, and has no decay inside or beyond the bands.
  Edges are cut at the exact tier boundaries (`exact_edge_access`).
- `to_h3(resolution, method)` rasterises the edge pieces to H3 cells with the optional `geohierarchy` package (`Max`, `Min`, `Mean`, `Sum`, length-weighted for the mean).
- The `walk` profile keeps a highway whitelist plus `foot=yes`, and ignores one-way tags. `from_pbf` crops to the AOI and keeps the connected part.
- UAA's score is therefore a property of a *location* with respect to a *supply set*. It has no origin–destination structure of its own.

## How it is turned into an origin–destination impedance

For a supply set made of one destination cell d, the UAA score at an origin o is exactly the tier of the network distance dist(o, d): 3, 2, 1, 0 for
≤400, ≤800, ≤1200, >1200 m. Running UAA once per destination cell would give the matrix; I compute the same matrix directly with UAA's own street network
(`StreetNetwork.from_pbf`, walk profile) and UAA's own routing (`routing.build_csr`, scipy Dijkstra), then **verify the equivalence** by running
`AccessibilityAnalyzer.run` for 20 random destination cells (seed 0) and reporting the share of origin cells whose UAA tier equals the tier from the matrix.
Cells are attached to the network as in E2 (cell centre joined to up to 4 nodes within 150 m, at least the nearest one), so the only change relative to E2 is
the network source and the impedance function.

## Data (identical to E2 except the street network)

- Trips, cells (H3 r9), exclusion of intra-cell trips, 50/50 household split (seed 2015), fit and test counts: those of `run_eod_e2.py` (`prep`), walk trips only
  (4 456 fit, 4 097 test). No new split, no re-run of any E2 network stage.
- Reused without recomputing: `data/e2_a_pie_pi_1.0.npy` (PI, θ = 1), `data/e2_a_pie_sp_None.npy` (SP), `data/e2am1_a_pie_sp_logdeg_2.0.npy` (SPpen,
  Amendment 1 choice, λ = 2), `e2_stage1.pkl`. Read-only from the original checkout.
- Network for the new rival: Geofabrik `chile-250101.osm.pbf` (the same extract date as the shapefile `chile-250101-free-shp` that E2 used), AOI = `BBOX` of
  `run_eod.py`, UAA `walk` profile. The E2 walk network comes from the shapefile with its own rules (`red_concepcion.regla`: everything except motorways).
  **They are not the same network.** I report node and kilometre counts and the share of cell centres within 150 m of a node, and I add the control SP_UAA below.

## Models (same logit: P(d|o) ∝ A_d · exp(V(o,d)), A_d free per cell by the fixed point of `fit_dest`, pseudo-count 0.5, diagonal excluded)

| Id | V(o, d) | Parameters | Network |
| --- | --- | --- | --- |
| R1 | −Σ_t β_t · 1[dist ∈ band t], bands 0–400, 400–800, 800–1200, >1200 m (first band is the reference, β_0 = 0) | 3 free | UAA |
| R1x | same with extra cuts at 2 000, 3 000 and 5 000 m: bands 0–400, …, 1200–2000, 2000–3000, 3000–5000, >5000 m (the cuts beyond 1200 m are **not** UAA's) | 6 free | UAA |
| R1b | −β · s(o,d), s the UAA score in {3,2,1,0} (what a planner would use as a numeric accessibility) | 1 | UAA |
| SP_UAA | −β · dist(o,d) | 1 | UAA (control: isolates the network from the impedance) |
| SP, SPpen, PI | the E2 impedances above (SPpen = log-degree λ = 2, the Amendment 1 choice; PI = θ = 1) | 1 each | shapefile |

Estimation for every model, including the E2 ones, by continuous maximum likelihood on the fit households (L-BFGS-B on the β's, alternating with the A_d fixed point
until the change is below 1e-7 per trip, as in `fit_nested`). β_t are bounded to [0, 20]. I also print the old grid-search value (`E.best`) for the three E2
impedances, to check that the continuous refit does not change them materially. Unreachable pairs get distance 1e3 km, as in E2.

The primary rival is **R1x**. Reason: the strict UAA cuts (R1) say nothing beyond 1 200 m, and the walking advantage of PI was found at >3 km (E7), so R1 alone
could not be fair to the planner's side. R1 (strict) is reported next to it and the criterion is read for both.

## Measures

- Primary: test log-likelihood per trip of P(d|o), **walking**, test households, with the 95 % CI of differences by bootstrap over origin cells
  (1 000 draws, `default_rng(0)`, the same index draws as E1/E2).
- Differences: PI − R1x, PI − R1, SPpen − R1x, R1x − SP, R1x − SP_UAA, SP_UAA − SP (network effect), R1b − R1x (does a linear score lose anything?).
- Per distance band 0–1, 1–2, 2–3, 3–5, >5 km (band of the E2 shortest-path distance of the test trip's origin–destination pair, as in `E7_MECANISMO_PIE.md`):
  the contribution of each band to the PI − R1x difference per test trip, with the same bootstrap.

## Criterion (fixed now)

- R1x is a **credible rival** if PI − R1x has a CI that includes 0 or is negative for walking.
- The path integral **beats threshold accessibility** if PI − R1x > 0 with a CI that excludes 0 for walking.
- Not more than the CIs show. A tie is reported as a tie. The same reading is given for R1 (strict).

## Secondary and exploratory (marked as such; they do not enter the criterion)

1. Bike and car with the same R1x structure on UAA `bike` and `drive` networks, cuts in km (1, 2, 3, 5, 8, 12), only if the walking part is done and cheap.
2. UAA POI layers from the PBF (supermarkets, schools and others) as a parametrised attractiveness, log A_d = Σ_k γ_k log(1 + POI_k(d)), compared across PI / SPpen / R1x.
   It does not replace the free A_d of the main analysis.
3. The nested joint model is **not** run: it would need new bike and car impedances on a UAA network and does not reuse existing results.

## Known comparability issues (to be reported with the results)

- UAA network vs the E2 shapefile network (different tag rules, one-way handling and cropping; same extract date).
- UAA's own `to_h3` aggregation is not used: it needs `geohierarchy`, which is an optional extra of UAA. Cells use the E2 centre-plus-connectors snapping instead,
  and the equivalence check above is the only place UAA's native pipeline runs.
- The step function is applied to network distance on the UAA graph; it is not Euclidean.
- Cells with no node within 150 m connect only through their nearest node.

## Files

Code `uaa_network.py`, `run_eod_uaa.py`; results `res_eod_uaa.json`, `UAA_RESULTS.md`, `figuras/uaa_rival.png`.
