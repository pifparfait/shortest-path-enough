"""prep_nymtc.py — E2N data: NYMTC RHTS 2010/11 linked single-mode trips between census tracts of a unit (rules in E2N_PROTOCOL.md).
  python -I prep_nymtc.py <LINKED_Public.csv> <tl_2010_36_tract10.shp> <outdir> <Manhattan|Brooklyn|NYC>
Writes <outdir>/<unit>/viajes.parquet and zonas.parquet (row-level data stay outside git); prints aggregates only."""
import json, os, sys
import numpy as np, pandas as pd, pyogrio
UNITS = {"Manhattan": ["36061"], "Brooklyn": ["36047"], "NYC": ["36005", "36047", "36061", "36081"]}  # NYC: Staten Island excluded (not connected in the walk network)
MODEMAP = {8.1: "a pie", 8.2: "bici", 1.0: "auto", 2.1: "auto", 2.2: "auto"}

def main(linked, tig, out, unit):
    t = pd.read_csv(linked, low_memory=False, usecols=["SAMPN", "PERNO", "LTRIPNO", "LTMODE_AGG", "OTRACT", "DTRACT"])
    rep = {"unit": unit, "rows": len(t)}
    t = t[t.LTMODE_AGG.isin(MODEMAP)]; rep["walk_bike_auto_modes"] = len(t)
    t = t.assign(modo=t.LTMODE_AGG.map(MODEMAP), oc=t.OTRACT.astype("int64").astype(str).str.zfill(11), dc=t.DTRACT.astype("int64").astype(str).str.zfill(11))
    cs = UNITS[unit]; t = t[t.oc.str[:5].isin(cs) & t.dc.str[:5].isin(cs)]; rep["in_unit_by_mode"] = t.modo.value_counts().to_dict()
    rep["same_tract_excluded"] = int((t.oc == t.dc).sum()); t = t[t.oc != t.dc]
    g = pyogrio.read_dataframe(tig, columns=["GEOID10", "INTPTLAT10", "INTPTLON10", "ALAND10"], read_geometry=False)
    g = g[g.GEOID10.str[:5].isin(cs)].rename(columns={"GEOID10": "GEOID"}).assign(lat=lambda d: d.INTPTLAT10.astype(float), lng=lambda d: d.INTPTLON10.astype(float))
    ok = t.oc.isin(g.GEOID) & t.dc.isin(g.GEOID); rep["tract_not_in_tiger"] = int((~ok).sum()); t = t[ok]
    t = t.assign(hh_id=t.SAMPN)
    rep["final"] = t.modo.value_counts().to_dict(); rep["final_total"] = len(t); rep["households"] = int(t.hh_id.nunique())
    rep["tracts_used"] = len(set(t.oc) | set(t.dc))
    d = os.path.join(out, unit); os.makedirs(d, exist_ok=True)
    t[["hh_id", "PERNO", "LTRIPNO", "modo", "oc", "dc"]].to_parquet(os.path.join(d, "viajes.parquet"))
    g[["GEOID", "lat", "lng", "ALAND10"]].to_parquet(os.path.join(d, "zonas.parquet"))
    print(json.dumps(rep, indent=1, default=int))
if __name__ == "__main__":
    main(*sys.argv[1:5])
