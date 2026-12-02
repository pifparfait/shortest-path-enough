# E4b. Option-order test (Twin Cities, Sonnet 5.5 30-shot): same trips, destinations listed in reverse order

Files: `e4b_reversed.py`, `e4b_reversed.json`; new LLM run by `../llm_costo/tc_batch_reversed.py` (Anthropic Batch API, same model, 30 shots, prompt template and trips as the original run; only the order of the ten candidate destinations is reversed, so D1 ↔ D10, D2 ↔ D9, …; the order of the 30 examples and of the modes is unchanged). 300 requests, 300 succeeded; 292 trips parsed in both orders; cost: see E3_extension_n300.md (about 0.016 USD per batch request, ≈ 5 USD for these 300 requests). Scoring as before: floor 10⁻⁴ and renormalisation; reversed-run probabilities are mapped back to the original destination labels; household-clustered bootstrap (B = 10,000, 225 households). The model does not accept a temperature setting on this API, so both runs use the provider default.

## Results (292 trips)

| | log-lik per decision [95% CI] |
|---|---|
| Sonnet, original order | −1.982 [−2.141, −1.834] |
| Sonnet, reversed order | −1.890 [−2.049, −1.737] |
| **Reversed − original (paired)** | **+0.093 [+0.005, +0.182]** (reversed better on 54% of trips) |
| Engine (PI) on the same trips | −2.057 |

- **Order changes Sonnet's score by about 0.09 nats**, small but with an interval that excludes zero. That is of the same size as the engine-minus-Sonnet gap in E3 (−0.08 [−0.17, +0.01]): in the reversed order Sonnet's lead over the engine is 0.17, in the original 0.08. The comparison with the LLM is therefore sensitive to the arbitrary order of options by about as much as the difference being measured.
- **Same trips, different order, different answers**: the top-1 destination is unchanged in only 66% of trips; the average Pearson correlation between the destination probabilities in the two orders is 0.84 and the average total-variation distance is 0.22.

## Position bias is attached to the position, not to the destination
Mean probability mass by presented position (expected 0.10 each):

| position | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| original order | 0.085 | 0.090 | 0.088 | 0.094 | 0.083 | 0.092 | 0.111 | 0.110 | 0.114 | **0.133** |
| reversed order | 0.069 | 0.084 | 0.083 | 0.088 | 0.087 | 0.085 | 0.111 | 0.112 | 0.125 | **0.155** |

The model favours late positions in both runs (average 0.144 on the last position and 0.077 on the first). The top-1 destination is the last-listed option in 45/292 trips (15.4%, one-sided binomial p = 0.002 against 10%) in the original order and 54/292 (18.5%, p = 8·10⁻⁶) in the reversed order. Since the same destinations move from the first to the last position and the preference for the last position persists, this is a genuine order effect of the LLM (recency bias), not a property of the destinations.

## Interpretation and limits
- Any LLM-versus-engine comparison should be reported as order-sensitive; a fairer LLM score would average over several random orders. Averaging the two orders here gives about −1.94, i.e. a lead over the engine of about 0.12 nats.
- One reversal is not a full permutation design (it checks the extreme of the order, not all orders), and mode order (walk, bike, car) and the order of the examples were not varied. Concepción was not tested.
- The effect on the engine is zero by construction (its probabilities do not depend on the listing order).
