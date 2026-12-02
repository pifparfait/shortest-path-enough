# R7 (b): LLM unparseable responses (P1.8) and the two benchmark configurations (11.4)

## P1.8 (stored caches only, no API call)

LL = mean log-likelihood per decision, probabilities floored at 1e-4. LL_all gives an unparseable response the uniform value ln(1/30); LL_valid averages parsed responses only.

| City | Model | Requested | Unparseable | % | LL_all | LL_valid |
|---|---|---|---|---|---|---|
| Concepción | Haiku 4.5, zero-shot | 500 | 1 | 0.2 | -4.0067 | -4.0079 |
| Concepción | Haiku 4.5, 30-shot | 500 | 1 | 0.2 | -3.4821 | -3.4822 |
| Concepción | Sonnet 5.5, zero-shot | 150 | 0 | 0.0 | -3.1123 | -3.1123 |
| Concepción | Sonnet 5.5, 30-shot (first 200) | 200 | 0 | 0.0 | -2.2280 | -2.2280 |
| Concepción | Sonnet 5.5, 30-shot (extension) | 100 | 0 | 0.0 | -2.2873 | -2.2873 |
| Concepción | Haiku 5.5, 30-shot | 300 | 0 | 0.0 | -2.8797 | -2.8797 |
| Concepción | Opus 5.5, 30-shot | 300 | 0 | 0.0 | -2.1173 | -2.1173 |
| Twin Cities | Sonnet 5.5, 30-shot | 300 | 2 | 0.7 | -2.0029 | -1.9936 |
| Twin Cities | Haiku 5.5, 30-shot | 300 | 0 | 0.0 | -2.6183 | -2.6183 |
| Twin Cities | Opus 5.5, 30-shot | 300 | 0 | 0.0 | -2.0883 | -2.0883 |

Other runs (parse counts only):

| City | Run | Requested | Unparseable | % |
|---|---|---|---|---|
| Concepción | Sonnet 5.5, permuted option order | 900 | 3 | 0.3 |
| Concepción | Sonnet 5.5, first attempt max_tokens=900 (discarded, rerun) | 150 | 150 | 100.0 |
| Twin Cities | Sonnet 5.5, reversed option order | 300 | 6 | 2.0 |
| Twin Cities | Sonnet 5.5, permuted option order | 900 | 17 | 1.9 |

Retries. The scripts call the SDK with max_retries=3; HTTP-level retries were not logged, so their number is unknown. Recorded resubmissions: (i) a first Concepción Sonnet 5.5 attempt with max_tokens = 900 returned no parseable answer in 150 of 150 calls (144 empty) and was discarded and rerun; (ii) the first Concepción Sonnet batch of the extension failed in all 100 requests because the model rejects the temperature parameter and was resubmitted without it; (iii) the Twin Cities extension logs show 112 errored requests in three consecutive attempts (188 of 300 answered) before the final run completed 300 of 300 with 0 errors.

## 11.4: configurations behind the two benchmark rows

| | B.6: 121 s, 2.8 GB | B.16: 112.7 s, 1.58 GB |
|---|---|---|
| Script | agents_scale/run_e9.py (res_e9.json) | review_r5/e2_baselines.py engine (e2_engine.json) |
| Precompute includes | impedance, policy and exact expected flows: walk 8.2 s + bike 107.5 s + car 4.8 s = 120.5 s, of which exact flows 14.2 s | impedance and policy only (112.7 s); exact flows would add about 14.4 s |
| Threads | not set in the script (library defaults); reported as one core | OMP, OpenBLAS, vecLib and MKL forced to 1 |
| Held in memory | model tensors, expected and simulated flows for all modes, and the policy | one method per process; the policy, without the E9 model tensors and flow arrays |
| Memory measure | peak resident set of the process, getrusage ru_maxrss / 1e9 (macOS bytes) | same |
| Run date (file time) | 11 Nov 2026 | 25 Nov 2026 |

Dense or sparse: the system I − W is factorised sparse (SciPy splu); the policy is stored as a DENSE float32 table log z of shape (network nodes × 1,682 destinations) per mode: 0.51 GB walk, 0.50 GB bike, 0.34 GB car (1.35 GB in total). The same machine was used (Mac, 14 cores). Versions were not logged by either run; the environment installed today has Python 3.13.3, NumPy 2.5.4, SciPy 1.18.1.
