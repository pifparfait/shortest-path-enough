"""
prep_tbi.py — E2B data preparation: Twin Cities TBI 2023 single-leg trips between block groups of Hennepin and Ramsey.

Output: data/tbi_viajes.parquet (trips) and data/zonas.parquet (block-group internal points, TIGER 2020).
Rules are those of E2B_PROTOCOLO.md.   python prep_tbi.py
"""
import os
import sys

import numpy as np
import pandas as pd
import pyogrio

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
COUNTIES = ("27053", "27123")
BIKE = {"Standard bicycle (my household's)", "Electric bicycle (my household's)", "Bike-share - electric bicycle",
        "Bike-share - standard bicycle", "Other rented bicycle", "Borrowed bicycle (e.g., a friend's)"}


def main():
    t = pd.read_csv(os.path.join(ROOT, "data/confirmatory/tbi_2023/5_trip.csv"), low_memory=False, encoding="utf-8-sig")
    rep = {"rows": len(t)}
    n = t.groupby("linked_trip_id")["trip_id"].transform("size")
    t = t[n == 1]; rep["single_leg_linked_trips"] = len(t)
    mode = pd.Series(np.nan, index=t.index, dtype=object)
    mode[t.mode_type == "Walk"] = "a pie"
    mode[(t.mode_type == "Micromobility") & t.mode_type_detailed.isin(BIKE)] = "bici"
    mode[t.mode_type.isin(["Household Vehicle", "Other Vehicle"])] = "auto"
    t = t.assign(modo=mode)
    rep["by_mode_all"] = t.modo.value_counts(dropna=False).to_dict()
    t = t[t.modo.notna()]
    ok = t.o_bg_2020.notna() & t.d_bg_2020.notna()
    rep["no_bg"] = int((~ok).sum()); t = t[ok]
    t = t.assign(o_bg=t.o_bg_2020.astype("int64").astype(str).str.zfill(12), d_bg=t.d_bg_2020.astype("int64").astype(str).str.zfill(12))
    t = t[t.o_bg.str[:5].isin(COUNTIES) & t.d_bg.str[:5].isin(COUNTIES)]
    rep["in_Hennepin_Ramsey"] = t.modo.value_counts().to_dict()
    rep["same_bg_excluded"] = int((t.o_bg == t.d_bg).sum())
    t = t[t.o_bg != t.d_bg]
    rep["final"] = t.modo.value_counts().to_dict(); rep["final_total"] = len(t)
    t[["hh_id", "person_id", "trip_id", "modo", "o_bg", "d_bg", "trip_weight", "distance_miles"]].to_parquet(os.path.join(HERE, "data", "tbi_viajes.parquet"))
    g = pyogrio.read_dataframe(os.path.join(HERE, "data/tiger/tl_2020_27_bg.shp"), columns=["GEOID", "INTPTLAT", "INTPTLON", "ALAND"], read_geometry=False)
    g = g[g.GEOID.str[:5].isin(COUNTIES)]
    g = g.assign(lat=g.INTPTLAT.astype(float), lng=g.INTPTLON.astype(float))
    g[["GEOID", "lat", "lng", "ALAND"]].to_parquet(os.path.join(HERE, "data", "zonas.parquet"))
    used = set(t.o_bg) | set(t.d_bg)
    rep["block_groups_in_counties"] = len(g); rep["block_groups_used"] = len(used)
    rep["households_final"] = int(t.hh_id.nunique())
    import json; print(json.dumps(rep, indent=1, default=int))


if __name__ == "__main__":
    main()
