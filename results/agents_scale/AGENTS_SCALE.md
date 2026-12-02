# E9: agents at scale (Gran Concepción, joint destination + mode, exact path-integral route policy)

Code: `e9_lib.py` (policy, exact flows, vectorised route sampler), `run_e9.py`, `fig_e9.py`. Results: `res_e9.json`, `res/e9_flows_Nmax.npz`, `fig_e9_scale.png`, log `e9.log`. Cost: 0 USD, one CPU core (numpy/scipy, no GPU, no LLM).

## Plain reading
Simulating **10^6 agents end to end** (real origin, destination + mode from the E2 model, then a full route on the OSM network drawn with the exact local policy) takes **about 3 minutes on one core and 2.8 GB of memory**, of which 2 minutes is a one-off precompute that does not grow with N. Per agent: 0.6 µs for the destination + mode decision, about 60 µs for the route. The simulation agrees with the exact analytic expectations, and the error falls as 1/√N, as pure sampling noise should.

## Set-up
- Model: E2 Concepción, PI impedance with θ = 1 (walk), 32 (bike), 1 (car); β and constants from `res_eod_e2.json` (nested model, μ = 1, i.e. the MNL with common A_d); A_d re-solved by the E2 fixed point on the training half. 1682 H3-r9 cells.
- Origins: drawn from the EOD origin-cell distribution (all 18,851 trips). Destination + mode: sampled from P(d,m|o) = P(d|o)·P(m|o,d).
- Routes: `π(u→v) = W_uv z_d(v)/z_d(u)`, `W_uv = deg(u)^-1 exp(−θ L_uv)`, absorbed at first arrival at d, on each mode's OSM network (walk 75.6k nodes, bike 74.9k, car 50.6k). z is stored as log z_d(u) (float32) so the policy is stable for any θ; bike (θ = 32) uses a per-destination potential shift.
- Exact expectations: expected edge flows and node occupancy are solved analytically from the same sparse LU (two transposed solves per destination, demand = q_o·P(d,m|o) at the origin nodes) and compared with the simulated link traversals and cell visits. Cell = H3 r9 cell of the node. Sanity check: the impedance recomputed here equals the saved E2 matrices to 4e-6 km.
- All N decisions and all N routes were simulated (no subsampling), every N.

## Time and memory (one core)
| Stage | Time | Notes |
|---|---|---|
| Impedance + z columns + exact flows, walk | 8 s | one LU, 1682 destinations |
| same, bike | 108 s | per-destination shift (θ = 32), 1682 LUs; walk/car need no shift |
| same, car | 5 s | |
| of which exact analytic flows | 14 s total | one-off, independent of N |
| Decisions, N = 10^4 / 10^5 / 10^6 | 0.01 / 0.06 / 0.58 s | 0.6 µs per agent |
| Routes, N = 10^4 / 10^5 / 10^6 | 0.8 / 6.0 / 60 s | 60–80 µs per agent (walk 36 µs, car 85 µs, bike 21 µs per route at 10^6) |
| Mean route length | walk 80, bike 47, car 188 links | no failed routes |
| Peak memory | 2.8 GB | dominated by the log z arrays (0.5 + 0.5 + 0.34 GB) and the 1682×1682×3 model tensors |

The precompute is paid once; afterwards every extra agent costs about 60 µs. No route enumeration and no stored paths.

## Agreement with the exact expectations
Relative RMSE = ‖sim − exact‖ / ‖exact‖; r = Pearson correlation; max abs diff in counts (scaled to the N agents simulated).

| N | destination shares: r / relRMSE | mode shares: max abs diff | walk links: r / relRMSE | car links: r / relRMSE | bike links: r / relRMSE | walk cells: r / relRMSE |
|---|---|---|---|---|---|---|
| 10^4 | 0.956 / 0.245 | 0.0048 | 0.830 / 0.55 | 0.983 / 0.17 | 0.59 / 1.26 | 0.978 / 0.19 |
| 10^5 | 0.995 / 0.078 | 0.0031 | 0.979 / 0.17 | 0.998 / 0.057 | 0.92 / 0.39 | 0.998 / 0.054 |
| 10^6 | 0.9995 / 0.024 | 0.0003 | 0.998 / 0.055 | 0.9998 / 0.018 | 0.991 / 0.13 | 0.9998 / 0.019 |

- The error drops by about √10 per decade of N in every row. The destination-share error equals the pure multinomial sampling noise (expected relRMSE 0.253, 0.080, 0.025), so the decision step has no excess error.
- At N = 10^6 the largest destination-share difference is 0.00022 of the agents; the largest mode-share difference is 0.0003 (exact shares walk 0.462, bike 0.044, car 0.494).
- Link-flow errors are about 1.6–1.8 times Poisson variance (dispersion index 1.8 walk, 1.6 car, 1.05 bike), as expected when agents share origins and destinations. Bike is noisier because only 4% of agents ride (44k routes at N = 10^6).
- `max_abs_diff` for single links reaches 328 (walk) and 419 (car) traversals at N = 10^6 on the busiest links (exact values in the thousands to tens of thousands).

## Limits
- One core only. Parallelising routes or origins would scale further; not needed here.
- Time per route grows with route length (car 188 links); with θ → small the policy walks further, with θ large it shortens.
- Exactness here is against the model's own expectation. It says nothing about fidelity to real traffic counts (that was E3).
- Absorption: agents stop at first arrival at d; the E2 impedance uses the full Z including revisits of d, which differs from the absorbed chain only by a destination-specific constant and does not change the policy.
