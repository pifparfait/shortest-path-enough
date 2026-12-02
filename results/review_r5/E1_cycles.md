# E1. Cycle frequency of routes sampled from the exact path-integral policy (Gran Concepción)

Files: `e1_cycles.py` (script), `e1_cycles.json` (all numbers), `r5_common.py` (model rebuild). No LLM/API calls, one core.

**Method.** The 10^6-agent run (`agents_scale`) stored only aggregated link/cell flows, not routes. So I rebuilt the same networks (walk 75,558 nodes / 204,270 edges, bike 74,879 / 202,328, car 50,621 / 125,112, identical to E9), the same exact policy π(u→v) = W_uv z_d(v)/z_d(u) with the final fitted θ per mode (walk 1, bike 32, car 1), and the same origin/destination/mode model. I drew 10^6 decisions and sampled the first 20,000 routes per mode with the E9 sampler, this time recording node and edge sequences. Mean route length reproduces E9 (walk 80.8, bike 47.4, car 187.8 links vs 80 / 47 / 188 stored), so this is the same distribution. Comparator: shortest path on the same directed graph (min length over parallel edges), same origin and destination nodes. Cost = Σ edge length (km, the L of the policy); no failed routes.
"Revisited node" = any node appearing more than once in the node sequence (origin included; the destination is absorbing so it appears once). "Immediate backtrack" = a position i with node(i+2) = node(i), i.e. u→v→u.

| Mode (θ) | routes | share with ≥1 revisited node | share with an immediate backtrack | cost ratio mean / median / **p95** / p99 / max | edge-count ratio mean / median / **p95** / p99 / max | mean edges: route vs shortest path |
|---|---|---|---|---|---|---|
| Walk (1) | 20,000 | **97.6%** | **97.4%** | 3.71 / 3.34 / **7.21** / 10.2 / 22.1 | 3.79 / 3.33 / **7.70** / 11.2 / 36.5 | 80.8 vs 22.2 |
| Bike (32) | 20,000 | **73.3%** | **73.0%** | 1.077 / 1.065 / **1.19** / 1.29 / 1.83 | 1.00 / 1.00 / **1.33** / 1.56 / 5.09 | 47.4 vs 49.7 |
| Car (1) | 20,000 | **99.2%** | **99.1%** | 2.28 / 2.00 / **4.18** / 5.90 / 14.5 | 2.43 / 2.19 / **4.38** / 6.25 / 15.7 | 187.8 vs 89.2 |

Extra: mean number of repeated node visits per route (Σ(count−1)): walk 41.3, bike 3.7, car 68.6. Mean immediate backtracks per route: walk 24.5, bike 3.3, car 41.6. Only 1.3% (walk), 4.4% (bike) and 0.5% (car) of routes have cost exactly equal to the shortest path.

**Reading.**
- The exact policy at θ = 1 is a high-entropy random walk with a drift: virtually every walk and car route (97–99%) revisits nodes and does immediate U-turns. Walk routes cost 3.7× the shortest path on average (p95 7.2×), car 2.3× (p95 4.2×). These are **not** plausible single-trip paths in the geometric sense; the model's θ = 1 per km is a weak penalty (a 1 km detour costs only a factor e⁻¹), and the policy is a *distribution over walks* whose expected link flows were validated, not a generator of realistic trajectories. Any claim about individual routes (path length, detours, cycles) from walk/car agents should be avoided or qualified; aggregate flows and cell visits are what the model supports.
- Bike (θ = 32) is nearly a shortest-path model: median cost ratio 1.065, p95 1.19. Edge counts are about equal to the shortest path's (the policy minimises length, not hop count). Still 73% of bike routes have a backtrack, but they are short (mean 3.3 U-turns on 47 links), typically at degree-1 spurs and connector edges.
- Caveat: backtracks include the zero-cost-looking connector/spur artefacts of the OSM graph (dead ends where the only way forward is back), so some are structural, not behavioural. I did not separate them.
