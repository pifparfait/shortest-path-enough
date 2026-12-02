# E4c. Sonnet 5.5 30-shot averaged over option orders (Concepción and Twin Cities)

Files: `e4c_permutations.py`, `e4c_conc.json`, `e4c_tc.json`; runs by `../llm_costo/perm_batch.py` (Anthropic Batch API; 3 random permutations of the ten candidate destinations per trip, 300 trips per city, 900 requests per city, all succeeded; same model, 30 shots, prompt template and trips; mode order fixed). Together with the original order (and, for Twin Cities, the reversed order of E4b) each trip is shown in 4 (Concepción) or 5 (Twin Cities) orders. Trips parsed in all orders: Concepción 297 (272 households), Twin Cities 276 (215 households). Scores as before (floor 10⁻⁴, renormalise; permuted answers mapped back to the original destination labels); household-clustered bootstrap, B = 10,000. Engine = Feynman PI. The cost of these runs is in the Anthropic console (promotional credit); about 0.016 USD per request, ≈ 29 USD for the 1,800 requests (see E3_extension_n300.md for the console figures).

## Sonnet per order and averaged (log-lik per decision [95% CI])

| | Concepción (n = 297) | Twin Cities (n = 276) |
|---|---|---|
| original order | −2.257 [−2.434, −2.083] | −2.008 [−2.172, −1.848] |
| reversed order | – | −1.889 [−2.057, −1.731] |
| random order 1 / 2 / 3 | −2.239 / −2.240 / −2.242 | −1.922 / −1.988 / −1.967 |
| **mean over orders** | **−2.245 [−2.417, −2.075]** | **−1.955 [−2.117, −1.800]** |
| log-lik of the order-averaged probabilities | −2.204 [−2.373, −2.037] | −1.880 [−2.037, −1.732] |
| Engine (PI), same trips | −2.271 [−2.521, −2.035] | −2.038 [−2.225, −1.855] |

## Engine minus Sonnet
| | Concepción | Twin Cities |
|---|---|---|
| Sonnet at a single order (range over orders) | −0.014 to −0.032 | −0.149 to −0.030 |
| **vs mean over orders** | **−0.026 [−0.163, +0.092]** | **−0.083 [−0.171, +0.006]** |
| vs order-averaged probabilities | −0.067 [−0.204, +0.052] | −0.158 [−0.252, −0.064] |

## Reading
- **Concepción is insensitive to the option order**: the four per-order means lie within 0.02 nats (sd of the order means 0.008), the excess mass on the last position is small (0.10–0.13 against 0.10 expected; the top-1 is the last-listed option in 10–14% of trips). The E3 conclusion stands (engine − Sonnet −0.03, non-inferior at 0.2 and 0.3, not at 0.1).
- **Twin Cities is sensitive**: per-order means range from −1.889 to −2.008 (sd 0.049); the last position receives 0.13–0.16 of the mass in every random order (top-1 at the last position in 14–20% of trips against 10%), so the recency effect of E4b is not specific to the reversed order. Depending on the order, engine − Sonnet ranges from −0.03 to −0.15; the average over orders is −0.083 [−0.171, +0.006], non-inferior at 0.2 and 0.3, not at 0.1 (same as E3 at n = 298).
- **Averaging the probabilities across orders (an ensemble that cancels position noise)** improves Sonnet by 0.04–0.08 nats and, in Twin Cities, puts it significantly ahead of the engine (−0.158 [−0.252, −0.064]); in Concepción the lead is not significant (−0.067 [−0.204, +0.052]). This ensemble costs 4–5 LLM calls per decision, so it is a stronger but even more expensive LLM benchmark, not a like-for-like comparison with a single call.
- For the paper: report Sonnet's single-order score as order-dependent (Twin Cities: range 0.12 nats); the "within 0.2 nats of Sonnet-30" statement holds for the mean over orders in both cities and for every single order in Concepción, but in Twin Cities the lower bounds are −0.25 (reversed order) and −0.22 (random order 1), so for those orders only a margin of 0.3 is met; against an order-averaged ensemble the Twin Cities gap is 0.16 nats (CI [0.06, 0.25]).
- Limits: modes were always listed walk, bike, car, the 30 examples were not reordered, one LLM and two cities. The Concepción original-order answers (first 200 trips) came from another API route with temperature 0.
