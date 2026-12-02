# E4. Probability-floor, smoothing and option-order sensitivity (stored LLM outputs)

Files: `e4_floor_order.py`, `e4_conc.json`, `e4_tc.json`. Stored responses only, no API call, no key read. Same identical trip sets as E3 (Concepción n = 150, all five LLM variants parsed on these trips; Twin Cities n = 119, Sonnet-30 only). Score = mean log probability of the true option among 30. Floor = clip below at the value then renormalise. Mixture = (1−w)·p + w/30.

## 1. Ranking by floor (mean log-lik; the engine does not use a floor)

Concepción (n = 150):

| setting | Sonnet-30 | Engine SPpen | Engine PI | Engine SP | Jev-30 | Sonnet zero-shot | Haiku-30 | Haiku zero-shot |
|---|---|---|---|---|---|---|---|---|
| floor 1e-6 | **−2.231** | −2.394 | −2.423 | −2.557 | −3.156 | −3.143 | −3.696 | −4.402 |
| floor 1e-5 | −2.231 | −2.394 | −2.423 | −2.557 | −3.049 | −3.127 | −3.635 | −4.234 |
| floor 1e-4 (published) | −2.231 | −2.394 | −2.423 | −2.557 | −2.942 | −3.112 | −3.574 | −4.065 |
| floor 1e-3 | −2.210 | −2.394 | −2.423 | −2.557 | −2.843 | −3.086 | −3.509 | −3.896 |
| floor 1e-2 | −2.226 | −2.394 | −2.423 | −2.557 | −2.812 | −3.061 | −3.328 | −3.612 |
| mixture w = 0.01 | −2.216 | −2.394 | −2.423 | −2.557 | −2.883 | −3.083 | −3.525 | −3.961 |
| mixture w = 0.05 | −2.203 | −2.394 | −2.423 | −2.557 | −2.804 | −3.033 | −3.436 | −3.795 |

Ranking is **Sonnet-30 > engine (SPpen > PI > SP) > Jev-30 ≈ Sonnet zero-shot > Haiku-30 > Haiku zero-shot, in every one of the 7 settings** (the only change: Sonnet zero-shot is ahead of Jev-30 at floor 1e-6 and behind it at all other settings). **Engine PI is rank 3 everywhere.** The engine's lead over Jev and Haiku is robust (≥ 0.38 nats at the most generous setting), and Sonnet-30's lead over the engine (0.19 for PI) is insensitive to the floor (0.19–0.22). The floor matters mainly for the weak models: Haiku zero-shot moves from −4.40 to −3.61 (11 true options assigned exactly 0), Jev-30 has 7 exact zeros on the true option; Sonnet-30 has none below 1e-4 and 9 trips below 0.01.

Twin Cities (n = 119; Sonnet-30 vs engine): floors 1e-6 to 1e-3 and both mixtures give Sonnet-30 −2.218 to −2.225 vs PI −2.238 (Sonnet nominally ahead, d = −0.02, see E3); **only at floor 1e-2 does the order flip (Sonnet −2.309, engine PI rank 1)**, since 9 of 119 Sonnet answers put < 1% on the true option. No exact zeros.

## 2. Option order

The 10 candidate destinations are presented as D1..D10 in a per-trip random shuffle (the true destination's position is stored and is uniform: Concepción counts [14,14,21,18,19,14,12,8,12,18], χ² p = 0.41; TC [10,13,10,10,13,12,14,16,13,8], p = 0.89); modes always in the order walk, bike, car. Each trip was shown in **one** order only, so **a counterfactual order effect (same trip, permuted options) is not recoverable** from stored data. What can be checked is position bias:
- **Sonnet-30 puts excess mass on the last position.** Mean probability on D10: Concepción 0.146, Twin Cities 0.160, against 0.10 expected (a true-position-uniform design). Its top-1 destination is D10 in 20/150 Concepción trips (13%; binomial p = 0.11, not significant) and **26/119 Twin Cities trips (22%, one-sided binomial p ≈ 1·10⁻⁴ against 10%)**; the Spearman correlation between position and mass is 0.45 (Conc, p = 0.19) and 0.62 (TC, p = 0.054) over only 10 positions. The other models show no clear trend (Jev ρ = 0.02; Haiku zero-shot 0.26; Haiku-30 0.26; Sonnet zero-shot 0.19; none significant).
- The bias does not translate into a visible loss: the per-trip score has no trend with the true destination's position (slope per position: Sonnet-30 +0.064 Conc, ≈ 0.00 TC; others ≤ 0.07). With random placement it acts as noise, not as a systematic advantage, but it means Sonnet's reported log-lik slightly understates what a position-debiased prompt could reach, and that its top-1 accuracy is not purely information-driven.
- Fully separating an order effect requires re-querying with permuted orders (new API calls), which I did not do.
