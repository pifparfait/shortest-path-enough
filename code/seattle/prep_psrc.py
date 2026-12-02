"""prep_psrc.py — E2C data: PSRC single-mode trips between King County tracts (rules of E2C_PROTOCOLO.md).   python prep_psrc.py"""
import json, os
import numpy as np, pandas as pd, pyogrio

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
TIG = os.path.join(HERE, "..", "twin_cities", "data", "tiger", "tl_2020_53_tract.shp")
MODEMAP = {"Walk": "a pie", "Bike": "bici", "Drive SOV": "auto", "Drive HOV2": "auto", "Drive HOV3+": "auto"}


def main():
    t = pd.read_csv(os.path.join(ROOT, "data/confirmatory/psrc_2017_2023/trips.csv"), low_memory=False, encoding="utf-8-sig",
                    usecols=["trip_id", "household_id", "person_id", "survey_year", "mode_class", "mode_2", "origin_tract_2020", "dest_tract_2020", "trip_weight", "distance_miles"])
    rep = {"rows": len(t)}
    t = t[t.mode_class.isin(MODEMAP)]; rep["five_mode_classes"] = len(t)
    t = t[t.mode_2.isna() | (t.mode_2 == "Missing Response")]; rep["no_secondary_mode"] = len(t)
    ok = t.origin_tract_2020.notna() & t.dest_tract_2020.notna(); rep["no_tract_2020"] = int((~ok).sum()); t = t[ok]
    f = lambda s: s.astype("int64").astype(str).str.zfill(11)
    t = t.assign(modo=t.mode_class.map(MODEMAP), oc=f(t.origin_tract_2020), dc=f(t.dest_tract_2020))
    t = t[t.oc.str[:5].eq("53033") & t.dc.str[:5].eq("53033")]; rep["king_county"] = t.modo.value_counts().to_dict()
    rep["same_tract_excluded"] = int((t.oc == t.dc).sum()); t = t[t.oc != t.dc]
    g = pyogrio.read_dataframe(TIG, columns=["GEOID", "INTPTLAT", "INTPTLON", "ALAND"], read_geometry=False)
    g = g[g.GEOID.str[:5].eq("53033")].assign(lat=lambda d: d.INTPTLAT.astype(float), lng=lambda d: d.INTPTLON.astype(float))
    t = t[t.oc.isin(g.GEOID) & t.dc.isin(g.GEOID)]
    rep["final"] = t.modo.value_counts().to_dict(); rep["final_total"] = len(t); rep["households"] = int(t.household_id.nunique())
    rep["tracts_used"] = len(set(t.oc) | set(t.dc))
    t.rename(columns={"household_id": "hh_id"})[["hh_id", "person_id", "trip_id", "survey_year", "modo", "oc", "dc", "trip_weight", "distance_miles"]].to_parquet(os.path.join(HERE, "data", "psrc_viajes.parquet"))
    g[["GEOID", "lat", "lng", "ALAND"]].to_parquet(os.path.join(HERE, "data", "zonas.parquet"))
    print(json.dumps(rep, indent=1, default=int))


if __name__ == "__main__":
    main()
