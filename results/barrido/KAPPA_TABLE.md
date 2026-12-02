# Kappa = beta/theta, nested PI joint model at chosen theta

Source: `res_k1_kappa_<city>.json` (`info_full.PI`: joint nested model fit, betas = exp-free coefficients `beta_walk/bike/car`, `mu` = nesting parameter). theta = `chosen_PI_theta`. kappa = beta_joint/theta. Interval = Wald 95% on beta (±1.96·se, delta-method for kappa with theta fixed; se from the fit Hessian, not bootstrap). Last column: stage-1 single-mode destination-fit beta and kappa (only where theta is on the new grid; n/a for old-grid thetas).

| city | mode | theta | beta_joint (se) | kappa joint | kappa Wald 95% | stage-1 beta | stage-1 kappa |
|---|---|---|---|---|---|---|---|
| Concepción | walk | 0.0625 | 0.04089 (0.00074) | 0.654 | [0.631, 0.677] | 0.03979 | 0.637 |
| Concepción | bike | 32 | 0.3705 (0.018) | 0.0116 | [0.0105, 0.0127] | n/a | n/a |
| Concepción | car | 0.0625 | 0.0105 (0.00039) | 0.168 | [0.156, 0.18] | 0.01 | 0.16 |
| Concepción | (mu) | | 1 | | | | |
| Twin Cities | walk | 0.0625 | 0.03482 (0.0006) | 0.557 | [0.538, 0.576] | 0.03161 | 0.506 |
| Twin Cities | bike | 0.25 | 0.02578 (0.00095) | 0.103 | [0.0957, 0.111] | 0.01995 | 0.0798 |
| Twin Cities | car | 4 | 0.1486 (0.0039) | 0.0371 | [0.0352, 0.0391] | n/a | n/a |
| Twin Cities | (mu) | | 1 | | | | |
| Seattle | walk | 2 | 0.2155 (0.0018) | 0.108 | [0.106, 0.11] | n/a | n/a |
| Seattle | bike | 0.5 | 0.03493 (0.00067) | 0.0699 | [0.0672, 0.0725] | 0.02511 | 0.0502 |
| Seattle | car | 16 | 0.142 (0.0017) | 0.00887 | [0.00866, 0.00909] | n/a | n/a |
| Seattle | (mu) | | 1 | | | | |
