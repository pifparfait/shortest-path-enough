# E5. More LLMs on the same task: Haiku 5.5 and Opus 5.5 (30-shot) against the engine and Sonnet 5.5

Files: `e5_more_llms.py`, `e5_more_llms.json`; runs by `../llm_costo/models_batch.py` (Anthropic Message Batches API, one batch per model and city, 300 requests each, all 1,200 succeeded; caches `llm_costo/out/cache_<city>_<model>_fs30.jsonl`). Same 300 held-out trips per city, same 30 solved examples (seed 123), same prompt and **original option order** as the Sonnet 5.5 extension (E3 extension). No temperature is sent (not accepted by these models) and no thinking or effort parameter (model defaults: thinking on, effort default); no server-side fallback. Scores: log probability of the true option among 30, probabilities floored at 10⁻⁴ and renormalised; no answer failed to parse. Household-clustered bootstrap (B = 10,000) for 95% intervals; engine = Feynman PI. Sonnet 5.5 30-shot is the stored extension run (Concepción 300 trips: 200 via Parley with temperature 0 and 100 via Anthropic batch; Twin Cities 298 parsed of 300).

## Results (log-lik per decision [95% CI]; n = 300 trips per city for the new models)

| City | Model | LL | top-1 option | parse failures | Model − engine [95% CI] | Model − Sonnet-30 [95% CI] |
|---|---|---|---|---|---|---|
| Concepción | **Opus 5.5, 30-shot** | **−2.117** [−2.253, −1.985] | 41.3% | 0 | **+0.156 [+0.025, +0.307]** | **+0.130 [+0.041, +0.221]** |
| | Sonnet 5.5, 30-shot | −2.248 [−2.425, −2.079] | | | −0.026 for engine − Sonnet (E3 ext.) | – |
| | Engine (PI), same trips | −2.274 | | | – | |
| | Haiku 5.5, 30-shot | −2.880 [−3.065, −2.700] | 30.3% | 0 | −0.606 [−0.770, −0.427] | −0.632 [−0.747, −0.520] |
| Twin Cities | **Opus 5.5, 30-shot** | −2.088 [−2.193, −1.989] | 32.3% | 0 | −0.011 [−0.115, +0.099] | **−0.092 [−0.170, −0.009]** |
| | Sonnet 5.5, 30-shot | −1.994 [−2.155, −1.843] | | | −0.078 for engine − Sonnet (E3 ext.) | – |
| | Engine (PI), same trips | −2.077 | | | – | |
| | Haiku 5.5, 30-shot | −2.618 [−2.761, −2.482] | 24.0% | 0 | −0.541 [−0.663, −0.418] | −0.614 [−0.739, −0.488] |

## Cost and latency (per decision; the console is authoritative for billed spend)
| Model | Mean input / output tokens (Concepción; Twin Cities) | List price per decision | Batch price (−50%) |
|---|---|---|---|
| Haiku 5.5 | 13,938 / 2,130; 13,959 / 2,488 | 0.0024–0.0026 USD | **≈ 0.0012–0.0013 USD** |
| Opus 5.5 | 13,938 / 724; 13,959 / 606 | 0.068–0.070 USD | **≈ 0.034–0.035 USD** |
| Sonnet 5.5 (for reference, E2/E3) | ≈ 13,900 / ≈ 420 | ≈ 0.032 USD | ≈ 0.016 USD |
| Engine | – | 0 | 0 (≈ 20 µs) |
The four batches used about 21.6 USD at the batch rate computed from tokens (Opus ≈ 21 USD, Haiku ≈ 0.7 USD); check the promotional credit in the console. Per-call latency is not observed for batch runs (a direct 3-trip pilot in Twin Cities took ≈ 11 s per call for Haiku 5.5, ≈ 6 s for Opus 5.5 and ≈ 10 s for Fable 5.2, including thinking time).

## Reading
- **Model size matters more than model generation.** Haiku 5.5 with 30 examples is far below the engine in both cities (−0.61 and −0.54 nats) and well below Sonnet (−0.63, −0.61), although it is newer than Haiku 4.5 (which scored −3.58 on the 150 identical Concepción trips). Smaller LLMs do not follow Sonnet: they lose to the engine even with local examples.
- **Opus 5.5 is the strongest LLM tested in Concepción**: +0.16 over the engine (interval excludes zero) and +0.13 over Sonnet-30. In Twin Cities it ties the engine (−0.01 [−0.12, +0.10]) and is *below* Sonnet-30 (−0.09 [−0.17, −0.01]). The ordering Sonnet vs Opus is therefore city-dependent, and neither dominates the engine consistently: the engine is within about 0.15 nats of the best LLM in each city but not better than the best one in Concepción.
- This changes the earlier wording that the engine "stays within 0.2 nats of a frontier LLM": that holds for Sonnet-30 (E3 extension) and for Opus in Twin Cities, but in Concepción Opus 5.5 is ahead by 0.16 [0.03, 0.31] nats, so the gap to the best frontier model reaches the 0.2-nat margin at the upper end.
- Opus 5.5 costs about 0.034 USD per decision at the batch rate (about twice Sonnet, 27 times Haiku), versus zero marginal cost for the engine.

## Limits
- One option order (the original), no permutations: E4b/E4c showed that order shifts a model's score by up to 0.1 nats in Twin Cities, so differences of that size between LLMs are within order noise.
- Default thinking and effort settings (not tuned per model); Haiku 5.5 uses 2,100–2,500 output tokens (thinking included).
- Fable 5.2 was not run in this round (only a 3-trip pilot); Concepción Sonnet answers are a mix of two API routes (see E3 extension).
