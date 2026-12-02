# E3 extension: Sonnet 5.5 30-shot vs engine with ~300 trips per city

Files: `e3_ext.py`, `e3ext_conc.json`, `e3ext_tc.json`; new LLM calls by `../llm_costo/tc_batch_extend.py` and `conc_batch_extend.py` (Anthropic **Batch** API, covered by the Max promotional credits; Twin Cities 112 new trips, Concepción 100 new trips; billed cost: about 0.016 USD per request at the batch rate (no prompt-caching discount was observed); the Claude console shows the promotional credit falling from 100 to 62.63 USD after the 212 extension requests, the 300 reversed-order requests and the 1,800 random-order requests of E4b/E4c, i.e. ≈ 37 USD for 2,312 requests; an earlier figure of 3.37 USD that I reported was read from the console before the usage had settled and is wrong. Same trips, same 30 shots (seed 123), same prompt and same model as before.
Backups of the earlier caches/results: `../llm_costo/out/backup_before_extension/`. Published `results_tc_claude-sonnet-5-5_fs30.json` is untouched; the n = 300 run is in `results_tc_ext_n300.json`.

**Differences from the original runs (read before using the numbers).**
- Sonnet 5.5 rejects the `temperature` parameter on the Anthropic API ("Extra inputs are not permitted"). Concepción trips 0–199 came from Parley with temperature 0; trips 200–299 (new) come from the Anthropic API without it, via the batch endpoint. Twin Cities trips 0–119 and 120–299 are both Anthropic API (the first 120 direct, the rest by batch, none with temperature).
- Trips are all trips with a parsed Sonnet answer (no other method required, so the Concepción set is 300, not the 150 of the identical-trip tables). Unparsed answers are dropped (Twin Cities 298 of 300).
- Household-clustered bootstrap, B = 10,000; NI by the lower 95% bound (CI rule). Engine = Feynman PI, also penalised SP and plain SP.

## Results (log-likelihood per decision, 30 options; d = engine − Sonnet)

| City | n trips (households) | Sonnet-30 | Engine PI | d = PI − Sonnet [95% CI] | NI δ = 0.10 / 0.20 / 0.30 | p (H0: d ≤ −δ) |
|---|---|---|---|---|---|---|
| Concepción | 300 (274) | −2.248 | −2.274 | **−0.026 [−0.168, +0.098]** | no / **yes** / **yes** | 0.14 / 0.009 / 0.0004 |
| Twin Cities | 298 (225) | −1.994 | −2.072 | **−0.078 [−0.168, +0.011]** | no / **yes** / **yes** | 0.32 / 0.004 / <0.0001 |

Penalised SP: Concepción d = −0.023 [−0.134, +0.081]; Twin Cities −0.104 [−0.191, −0.019]. Plain SP: Concepción −0.152 [−0.387, +0.031] (not NI at any margin); Twin Cities −0.092 [−0.188, +0.005]. Sonnet is better on 37–39% (Concepción) and 50–52% (Twin Cities) of the trips.

## What changes relative to E3 (n = 150 / 119)
- **Concepción**: the n = 150 result (d = −0.19, not NI at any margin) moves to d = −0.03 with 300 trips and **non-inferiority at δ = 0.20 and 0.30 holds**; the earlier gap came largely from the first 150 trips (the 150 identical trips were those also answered by Sonnet zero-shot). The new 100 trips alone come from a different API route (no temperature), so a route effect cannot be excluded.
- **Twin Cities**: Sonnet's lead grows from −0.02 (n = 119) to −0.08, with the CI now just touching zero ([−0.168, +0.011]); NI at 0.20 and 0.30 still holds, not at 0.10. Note that the Twin Cities mean scores of both engine and Sonnet are better on the larger set (−2.07 and −1.99 vs −2.24 and −2.22), so the extra 180 trips are easier on average (sampling variability of the trip set).
- With 300 trips the data can exclude differences larger than about 0.2 nats in either city but not a difference of 0.1: the engine is **within 0.2 nats of Sonnet-30, not shown to be within 0.1**.
- E4 (floors, order) and F1 (learning curves) were **not** rerun on the new trips.
