# Multiverse of K1 (PI − rival), reuse of stored results only

No model was refit and no per-trip arrays were available (only per-origin bootstraps already stored in the result files). Legend: **[stored]** = value read from the stored file (point and CI exactly as published); **[derived]** = difference of two stored test LLs (point only, no CI because per-trip data are not stored); **n/a** = not stored. All LL are held-out log-likelihood per test trip (joint = destination + mode choice). Models: imp ∈ {SP shortest path, SPpen = best penalised shortest path chosen on the fit half (logdeg or per-crossing step), PI path integral} × attractiveness/mode structure ∈ {nested, mnl, separate, b1, b2} (b1/b2 only in Twin Cities and Seattle).


## Concepción

### Held-out LL per trip, every stored model [stored]

| imp/struct | joint | dest | mode | walk | bike | car |
|---|---|---|---|---|---|---|
| PI/mnl | -6.1538 | -5.6038 | -0.5500 | -4.6401 | -8.6503 | -7.2731 |
| SP/mnl | -6.2698 | -5.6390 | -0.6308 | -4.8512 | -8.6649 | -7.3147 |
| SPpen/mnl | -6.1810 | -5.6284 | -0.5526 | -4.6779 | -8.6674 | -7.2920 |
| PI/nested | -6.1538 | -5.6037 | -0.5500 | -4.6400 | -8.6494 | -7.2732 |
| SP/nested | -6.2698 | -5.6390 | -0.6308 | -4.8512 | -8.6641 | -7.3147 |
| SPpen/nested | -6.1809 | -5.6280 | -0.5529 | -4.6762 | -8.6628 | -7.2937 |
| PI/separate | -6.3022 | -5.6195 | -0.6827 | -4.7285 | -9.4159 | -7.4275 |
| SP/separate | -6.3539 | -5.6430 | -0.7109 | -4.8246 | -9.4231 | -7.4442 |
| SPpen/separate | -6.3080 | -5.6364 | -0.6716 | -4.7307 | -9.4189 | -7.4366 |

### Pairwise gains, joint (point; CI only for the stored comparisons)

| struct | PI − SPpen | PI − SP | SPpen − SP |
|---|---|---|---|
| mnl | +0.0273 [derived] | +0.1160 [derived] | +0.0888 [derived] |
| nested | +0.0272 [+0.0160, +0.0371] [stored] | +0.1160 [derived] | +0.0888 [+0.0534, +0.1283] [stored] |
| separate | +0.0058 [derived] | +0.0517 [derived] | +0.0459 [derived] |

### PI − SPpen by mode, nested [stored, bootstrap over origin cells, 1,000 draws]

| mode | gain [CI95] |
|---|---|
| walk | +0.0361 [+0.0126, +0.0551] |
| bike | +0.0134 [-0.0124, +0.0433] |
| car | +0.0205 [+0.0085, +0.0328] |

### 'Best rival' column: best of {SP, SPpen} chosen on the FIT half, PI gain reported on the TEST half

SPpen is itself the best penalised path (logdeg or per-crossing step; grid in stage-1 profiles) chosen on the fit half. The per-crossing grids and their individual test LLs are not stored, so the 'best of {SP, SPpen, per-crossing}' is the best of {SP, stored SPpen}.

| mode | SP ll_fit | SPpen ll_fit (kind, param) | PI ll_fit (θ) | best rival on fit | PI − best rival on test |
|---|---|---|---|---|---|
| walk | -3.6385 | -3.5809 (sp_logdeg, 1.0) | -3.5723 (θ=1.0) | SPpen | +0.0361 [+0.0126, +0.0551] [stored] |
| bike | -4.6637 | -4.6622 (sp_step, 0.02) | -4.6604 (θ=32.0) | SPpen | +0.0134 [-0.0124, +0.0433] [stored] |
| car | -5.9622 | -5.9423 (sp_step, 1.28) | -5.9491 (θ=1.0) | SPpen | +0.0205 [+0.0085, +0.0328] [stored] |

### Extended θ grid (down to 1/16) [stored from `res_k1_theta_conc.json`]

Published K1 (θ grid ≥1): +0.0272 [+0.0160, +0.0371]. PI θ changed on fit: True; chosen PI θ: {'walk': 0.0625, 'bike': 32.0, 'car': 0.0625}.

| subset | PI(new θ) − SPpen [CI95] |
|---|---|
| all | +0.0333 [+0.0214, +0.0439] |
| walk | +0.0511 [+0.0260, +0.0732] |
| bike | +0.0091 [-0.0171, +0.0343] |
| car | +0.0197 [+0.0070, +0.0320] |

Nested test LL: PI(new θ) -6.1477, SPpen -6.1809.

### Hot-limit and walk-only hybrid (exploratory) [stored from `res_k1_hybrid_hot_conc.json`]

Test LL: HYB -6.1626, SPpen -6.1809, PI -6.1477, PIhot -6.1640 (hot θ = 0.00390625).

| comparison | all | walk | bike | car |
|---|---|---|---|---|
| PI - SPpen | +0.0333 [+0.0214, +0.0439] | +0.0511 [+0.0260, +0.0732] | +0.0091 [-0.0171, +0.0343] | +0.0197 [+0.0070, +0.0320] |
| PIhot - SPpen | +0.0169 [+0.0018, +0.0303] | +0.0328 [+0.0040, +0.0595] | +0.0727 [-0.0135, +0.1768] | -0.0009 [-0.0182, +0.0176] |
| PI - PIhot | +0.0163 [+0.0091, +0.0234] | +0.0183 [+0.0048, +0.0307] | -0.0635 [-0.1537, +0.0076] | +0.0206 [+0.0098, +0.0307] |
| HYB - SPpen | +0.0184 [+0.0071, +0.0289] | +0.0449 [+0.0195, +0.0676] | -0.0105 [-0.0271, +0.0050] | -0.0023 [-0.0109, +0.0064] |
| HYB - PI | -0.0149 [-0.0200, -0.0097] | -0.0062 [-0.0122, +0.0003] | -0.0197 [-0.0359, -0.0042] | -0.0221 [-0.0317, -0.0125] |

## Twin Cities

### Held-out LL per trip, every stored model [stored]

| imp/struct | joint | dest | mode | walk | bike | car |
|---|---|---|---|---|---|---|
| PI/b1 | -6.2590 | -5.8359 | -0.4231 | n/a | n/a | n/a |
| SP/b1 | -6.3086 | -5.8880 | -0.4206 | n/a | n/a | n/a |
| SPpen/b1 | -6.2466 | -5.8247 | -0.4219 | n/a | n/a | n/a |
| PI/b2 | -6.1734 | -5.7953 | -0.3781 | n/a | n/a | n/a |
| SP/b2 | -6.2147 | -5.8259 | -0.3887 | n/a | n/a | n/a |
| SPpen/b2 | -9.5600 | -6.4881 | -3.0719 | n/a | n/a | n/a |
| PI/mnl | -6.2180 | -5.8562 | -0.3618 | -5.6010 | -9.5039 | -6.2188 |
| SP/mnl | -6.2313 | -5.8763 | -0.3549 | -5.4620 | -9.3863 | -6.2559 |
| SPpen/mnl | -6.2498 | -5.8584 | -0.3914 | -5.9066 | -9.4704 | -6.2154 |
| PI/nested | -6.2179 | -5.8562 | -0.3618 | -5.5995 | -9.5072 | -6.2189 |
| SP/nested | -6.2313 | -5.8764 | -0.3549 | -5.4637 | -9.3817 | -6.2558 |
| SPpen/nested | -6.2498 | -5.8586 | -0.3913 | -5.9090 | -9.4753 | -6.2150 |
| PI/separate | -6.2843 | -5.8457 | -0.4386 | -5.7543 | -10.8356 | -6.2418 |
| SP/separate | -6.3339 | -5.8933 | -0.4406 | -5.8848 | -10.8758 | -6.2808 |
| SPpen/separate | -6.2719 | -5.8382 | -0.4337 | -5.7217 | -10.8383 | -6.2318 |

### Pairwise gains, joint (point; CI only for the stored comparisons)

| struct | PI − SPpen | PI − SP | SPpen − SP |
|---|---|---|---|
| b1 | -0.0124 [derived] | +0.0496 [derived] | +0.0620 [derived] |
| b2 | +3.3866 [derived] | +0.0413 [derived] | -3.3453 [derived] |
| mnl | +0.0318 [derived] | +0.0132 [derived] | -0.0185 [derived] |
| nested | +0.0319 [+0.0248, +0.0390] [stored] | +0.0134 [derived] | -0.0185 [-0.0353, -0.0039] [stored] |
| separate | -0.0124 [derived] | +0.0496 [derived] | +0.0620 [derived] |

### PI − SPpen by mode, nested [stored, bootstrap over origin cells, 1,000 draws]

| mode | gain [CI95] |
|---|---|
| walk | +0.3095 [+0.2781, +0.3393] |
| bike | -0.0318 [-0.0565, -0.0043] |
| car | -0.0039 [-0.0095, +0.0022] |

### 'Best rival' column: best of {SP, SPpen} chosen on the FIT half, PI gain reported on the TEST half

SPpen is itself the best penalised path (logdeg or per-crossing step; grid in stage-1 profiles) chosen on the fit half. The per-crossing grids and their individual test LLs are not stored, so the 'best of {SP, SPpen, per-crossing}' is the best of {SP, stored SPpen}.

| mode | SP ll_fit | SPpen ll_fit (kind, param) | PI ll_fit (θ) | best rival on fit | PI − best rival on test |
|---|---|---|---|---|---|
| walk | -3.0530 | -2.9130 (sp_step, 5.12) | -2.9474 (θ=1.0) | SPpen | +0.3095 [+0.2781, +0.3393] [stored] |
| bike | -4.6991 | -4.6617 (sp_step, 0.08) | -4.6612 (θ=4.0) | SPpen | -0.0318 [-0.0565, -0.0043] [stored] |
| car | -5.5821 | -5.5241 (sp_step, 0.32) | -5.5375 (θ=4.0) | SPpen | -0.0039 [-0.0095, +0.0022] [stored] |

### Extended θ grid (down to 1/16) [stored from `res_k1_theta_tc.json`]

Published K1 (θ grid ≥1): +0.0319 [+0.0248, +0.0390]. PI θ changed on fit: True; chosen PI θ: {'walk': 0.0625, 'bike': 0.25, 'car': 4.0}.

| subset | PI(new θ) − SPpen [CI95] |
|---|---|
| all | +0.0292 [+0.0219, +0.0366] |
| walk | +0.2880 [+0.2513, +0.3261] |
| bike | -0.0428 [-0.0721, -0.0136] |
| car | -0.0038 [-0.0093, +0.0026] |

Nested test LL: PI(new θ) -6.2206, SPpen -6.2498.

### Hot-limit and walk-only hybrid (exploratory) [stored from `res_k1_hybrid_hot_tc.json`]

Test LL: PI -6.2206, HYB -6.2031, SPpen -6.2498, PIhot -6.2351 (hot θ = 0.00390625).

| comparison | all | walk | bike | car |
|---|---|---|---|---|
| PI - SPpen | +0.0292 [+0.0219, +0.0366] | +0.2880 [+0.2513, +0.3261] | -0.0428 [-0.0721, -0.0136] | -0.0038 [-0.0093, +0.0026] |
| PIhot - SPpen | +0.0147 [+0.0030, +0.0269] | +0.2503 [+0.1928, +0.3212] | -0.1017 [-0.1526, -0.0476] | -0.0141 [-0.0238, -0.0041] |
| PI - PIhot | +0.0145 [+0.0047, +0.0242] | +0.0377 [-0.0076, +0.0797] | +0.0589 [+0.0027, +0.1118] | +0.0103 [+0.0006, +0.0208] |
| HYB - SPpen | +0.0467 [+0.0395, +0.0552] | +0.3627 [+0.3163, +0.4099] | -0.0377 [-0.0461, -0.0281] | +0.0063 [+0.0021, +0.0106] |
| HYB - PI | +0.0175 [+0.0129, +0.0224] | +0.0748 [+0.0511, +0.0968] | +0.0051 [-0.0217, +0.0317] | +0.0101 [+0.0053, +0.0152] |

## Seattle

### Held-out LL per trip, every stored model [stored]

| imp/struct | joint | dest | mode | walk | bike | car |
|---|---|---|---|---|---|---|
| PI/b1 | -4.9630 | -4.4173 | -0.5457 | n/a | n/a | n/a |
| SP/b1 | -5.0130 | -4.4522 | -0.5608 | n/a | n/a | n/a |
| SPpen/b1 | -4.9558 | -4.4095 | -0.5463 | n/a | n/a | n/a |
| PI/b2 | -4.8467 | -4.3765 | -0.4702 | n/a | n/a | n/a |
| SP/b2 | -4.8893 | -4.4049 | -0.4844 | n/a | n/a | n/a |
| SPpen/b2 | -4.8423 | -4.3741 | -0.4682 | n/a | n/a | n/a |
| PI/mnl | -4.9344 | -4.3929 | -0.5415 | -4.1458 | -7.8326 | -5.0433 |
| SP/mnl | -4.9245 | -4.4088 | -0.5157 | -4.0751 | -7.7276 | -5.0571 |
| SPpen/mnl | -4.9578 | -4.3965 | -0.5613 | -4.2494 | -7.8037 | -5.0439 |
| PI/nested | -4.9344 | -4.3931 | -0.5413 | -4.1473 | -7.8337 | -5.0428 |
| SP/nested | -4.9245 | -4.4088 | -0.5157 | -4.0753 | -7.7275 | -5.0570 |
| SPpen/nested | -4.9578 | -4.3966 | -0.5612 | -4.2508 | -7.8052 | -5.0434 |
| PI/separate | -4.8538 | -4.3752 | -0.4786 | -3.9384 | -7.7688 | -5.0018 |
| SP/separate | -4.9038 | -4.4078 | -0.4959 | -4.0078 | -7.8304 | -5.0451 |
| SPpen/separate | -4.8466 | -4.3718 | -0.4748 | -3.9399 | -7.7717 | -4.9913 |

### Pairwise gains, joint (point; CI only for the stored comparisons)

| struct | PI − SPpen | PI − SP | SPpen − SP |
|---|---|---|---|
| b1 | -0.0072 [derived] | +0.0500 [derived] | +0.0572 [derived] |
| b2 | -0.0044 [derived] | +0.0426 [derived] | +0.0470 [derived] |
| mnl | +0.0234 [derived] | -0.0099 [derived] | -0.0333 [derived] |
| nested | +0.0234 [+0.0141, +0.0320] [stored] | -0.0100 [derived] | -0.0334 [-0.0496, -0.0170] [stored] |
| separate | -0.0072 [derived] | +0.0500 [derived] | +0.0572 [derived] |

### PI − SPpen by mode, nested [stored, bootstrap over origin cells, 1,000 draws]

| mode | gain [CI95] |
|---|---|
| walk | +0.1035 [+0.0808, +0.1215] |
| bike | -0.0285 [-0.0590, +0.0027] |
| car | +0.0006 [-0.0129, +0.0135] |

### 'Best rival' column: best of {SP, SPpen} chosen on the FIT half, PI gain reported on the TEST half

SPpen is itself the best penalised path (logdeg or per-crossing step; grid in stage-1 profiles) chosen on the fit half. The per-crossing grids and their individual test LLs are not stored, so the 'best of {SP, SPpen, per-crossing}' is the best of {SP, stored SPpen}.

| mode | SP ll_fit | SPpen ll_fit (kind, param) | PI ll_fit (θ) | best rival on fit | PI − best rival on test |
|---|---|---|---|---|---|
| walk | -2.7774 | -2.7280 (sp_step, 0.16) | -2.7224 (θ=2.0) | SPpen | +0.1035 [+0.0808, +0.1215] [stored] |
| bike | -4.2062 | -4.1516 (sp_step, 0.16) | -4.1527 (θ=4.0) | SPpen | -0.0285 [-0.0590, +0.0027] [stored] |
| car | -4.7175 | -4.6592 (sp_step, 0.32) | -4.6711 (θ=16.0) | SPpen | +0.0006 [-0.0129, +0.0135] [stored] |

### Extended θ grid (down to 1/16) [stored from `res_k1_theta_seattle.json`]

Published K1 (θ grid ≥1): +0.0234 [+0.0141, +0.0320]. PI θ changed on fit: True; chosen PI θ: {'walk': 2.0, 'bike': 0.5, 'car': 16.0}.

| subset | PI(new θ) − SPpen [CI95] |
|---|---|
| all | +0.0187 [+0.0068, +0.0290] |
| walk | +0.1028 [+0.0804, +0.1209] |
| bike | -0.0142 [-0.0386, +0.0104] |
| car | -0.0063 [-0.0238, +0.0092] |

Nested test LL: PI(new θ) -4.9392, SPpen -4.9578.

### Hot-limit and walk-only hybrid (exploratory) [stored from `res_k1_hybrid_hot_seattle.json`]

Test LL: HYB -4.9252, PI -4.9392, SPpen -4.9578, PIhot -4.9723 (hot θ = 0.00390625).

| comparison | all | walk | bike | car |
|---|---|---|---|---|
| PI - SPpen | +0.0187 [+0.0068, +0.0290] | +0.1028 [+0.0804, +0.1209] | -0.0142 [-0.0386, +0.0104] | -0.0063 [-0.0238, +0.0092] |
| PIhot - SPpen | -0.0144 [-0.0266, -0.0036] | +0.0579 [+0.0173, +0.0918] | +0.0226 [-0.0116, +0.0583] | -0.0390 [-0.0511, -0.0270] |
| PI - PIhot | +0.0331 [+0.0161, +0.0496] | +0.0449 [+0.0065, +0.0838] | -0.0368 [-0.0705, -0.0063] | +0.0327 [+0.0099, +0.0554] |
| HYB - SPpen | +0.0326 [+0.0283, +0.0371] | +0.0977 [+0.0780, +0.1133] | -0.0405 [-0.0491, -0.0315] | +0.0157 [+0.0104, +0.0214] |
| HYB - PI | +0.0140 [+0.0046, +0.0255] | -0.0051 [-0.0152, +0.0048] | -0.0263 [-0.0565, +0.0044] | +0.0220 [+0.0083, +0.0383] |

## Exact reuse versus recomputed

- Everything above is exact reuse of stored values ([stored]) or a plain subtraction of stored test LLs ([derived]). Nothing was refit or re-bootstrapped.
- Not available: per-trip LL arrays (so no CIs for PI − SP and the non-nested structures); per-mode test LL for TC/Seattle models other than separate; test LL of the individual per-crossing grid points.
- Seattle and Twin Cities PI − SP CIs can be obtained only by rerunning the stage-2 fits.
