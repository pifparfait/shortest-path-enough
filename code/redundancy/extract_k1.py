"""Collect existing outcomes (no model is re-run). Run from the repo root: python feynman/redundancy/extract_k1.py"""
import json, csv, os
R = "feynman"
SRC = {"Concepcion": "gran_concepcion/res_eod_e2.json", "TwinCities": "twin_cities/res_e2b.json", "Seattle": "seattle/res_e2c.json"}
MODE = {"walk": "walk", "bike": "bike", "car": "car"}
# joint-model K1 (nested PI - nested SP-pen, test sample) as printed in the E2/E2B/E2C reports (copied by hand, report line refs in protocol)
K1_JOINT = {("Concepcion", "walk"): 0.039, ("Concepcion", "bike"): 0.030, ("Concepcion", "car"): 0.022,
            ("TwinCities", "walk"): 0.310, ("TwinCities", "bike"): -0.032, ("TwinCities", "car"): -0.004,
            ("Seattle", "walk"): 0.103, ("Seattle", "bike"): -0.028, ("Seattle", "car"): 0.001}
rows = []
for city, f in SRC.items():
    d = json.load(open(os.path.join(R, f)))["chosen_network_params"]
    for m in MODE:
        x = d[m]; pi, sp, pen = x["PI"]["ll_fit"], x["SP"]["ll_fit"], x["SPpen"]["ll_fit"]
        rows.append(dict(city=city, mode=m, K1s_vs_SPpen=round(pi - pen, 4), K1s_vs_SP=round(pi - sp, 4),
                         K1_joint=K1_JOINT[(city, m)], pi_theta=x["PI"]["param"], sppen_param=x["SPpen"]["param"], sppen_kind=x["SPpen"]["kind"]))
w = csv.DictWriter(open("feynman/redundancy/outcomes_k1.csv", "w", newline=""), fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print(r)
