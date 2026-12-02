# F2. Contraction-hierarchies baseline (Customizable CH, RoutingKit via `pyroutingkit`)

Files: `f2_cch.py`, `f2_cch.json`, `f2_cch.log`. Compare with `E2_baselines.md`. Same Concepción networks (walk 75,558 / bike 74,879 / car 50,621 nodes), same edge lengths, **same 10^6 agents** (seed 777, first N), same machine, one thread, wall clock, single run. No LLM calls.

**What was run.** The package `pyroutingkit` 0.2.1 (PyPI; prebuilt macOS arm64 wheel; bindings of RoutingKit's *Customizable* Contraction Hierarchies, inertial-flow node ordering) was installed with plain `pip` into a new temporary venv outside the repo (not `.venv_hABM`). The first attempt was blocked by the session's safety classifier; after your "puedes seguir" the retry went through. It is a small third-party compiled package I could not audit, used only for this timing; the venv is in the scratchpad and can be deleted. OpenMP is not enabled (`HAS_OPENMP = False`), so queries and customisation are single-threaded.

**Setup.** Weights = edge length in decimetres (uint32, rounded, minimum 1). Precompute = `build_topology` (ordering + contraction) + `customize_weights`, once per mode. Per agent: `cch.query(origin node, destination node)` returns (distance, node path) as a Python tuple (path materialised, as in E2). OSM graph build and the OD matrix are excluded, as in E2. Path lengths agree with E2's Dijkstra routes (mean nodes per route 23.1 walk, 51 bike, 90 car vs 22.2 / 49.7 / 89.2 edges), so routes are shortest paths up to the decimetre rounding; I did not compare path identity query by query.

## Results

| Method | Precompute (s) | Sampling per agent (µs) at 10^4 / 10^5 / 10^6 | End-to-end (s) 10^4 / 10^5 / 10^6 | Peak RSS |
|---|---|---|---|---|
| **CCH** (this run) | **2.97** (walk 1.17, bike 1.15, car 0.66; customisation 8 ms each) | 11.4 / 11.1 / 10.2 | **3.1 / 4.2 / 13.8** | 0.40 GB |
| Dijkstra per origin zone + tree lookup (E2a) | 29.8 | 4.6 / 1.3 / 0.94 | 29.9 / 30.0 / 31.4 | 1.32 GB |
| Shortest path + detours (E2d) | 28.6 | 12.5 / 4.7 / 3.8 | 28.7 / 29.2 / 33.0 | 1.56 GB |
| Engine, exact stochastic policy (E2) | 112.7 | 91.8 / 67.9 / 69.6 | 113.6 / 119.5 / 182.9 | 1.58 GB |
| Conventional RL, per-agent loop (E2c, extrapolated) | 112.7 | ≈ 585 | 118.5 / 171.1 / 697.5 | 1.14 GB |

End-to-end = precompute + 0.65 µs/agent decision draw + sampling. Per-mode sampling at 10^6: walk 4.6 s, bike 0.5 s, car 5.1 s.

## Reading
- CCH precomputes in 3 s (10× less than the per-origin Dijkstra tables, 38× less than the engine) and uses a third of the memory (no n × 1,682 tables), at a cost of about 10 µs per query, which is about 11× slower per agent than the Dijkstra tree lookup (0.94 µs) but 7× faster than the engine's sampler. Over 10^6 agents the totals are CCH 13.8 s, Dijkstra tables 31 s, engine 183 s. CCH wins end to end at every N tested here, including 10^4.
- This reinforces the E2 conclusion: against a deterministic shortest-path generator the engine is about 13× slower end to end at 10^6 agents (183 s vs 13.8 s) and 38× slower in precompute; its advantage is that routes are draws from the model's exact stochastic policy, with analytic flows from the same factorisation, not speed.
- Caveats: one run each; the CCH query materialises paths through the Python/C++ boundary (about 10 µs includes that); CCH is a customisable variant of CH (the standard CH would be of similar order for single-pair queries, not measured); the 10 µs figure is for one thread without OpenMP.
