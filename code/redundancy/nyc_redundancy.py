"""nyc_redundancy.py — R1-R3 walk redundancy for NYC units (see NYC_PROTOCOL.md).
  python -I feynman/redundancy/nyc_redundancy.py <geofabrik roads.shp> <census county .shp> <unit: NYC|Manhattan|Brooklyn|Queens|Bronx>
"""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import redundancy as R
from redundancy import red_tc
import pyogrio, shapely
from shapely.ops import unary_union

UNITS = {"NYC": ["061", "047", "081", "005", "085"], "Manhattan": ["061"], "Brooklyn": ["047"], "Queens": ["081"], "Bronx": ["005"]}

def main(roads, cty, unit):
    c = pyogrio.read_dataframe(cty); c = c[(c.STATEFP == "36") & (c.COUNTYFP.isin(UNITS[unit]))].to_crs(4326)
    poly = unary_union(c.geometry.values); bbox = poly.bounds
    cen = poly.centroid; red_tc.LNG0, red_tc.LAT0 = cen.x, cen.y; red_tc.KX = 111.32 * np.cos(np.radians(cen.y))
    df = red_tc.leer_vias(roads, bbox); shapely.prepare(poly)
    df = df[shapely.intersects(poly, df.geometry.values)]
    res = {"unit": unit, "counties": UNITS[unit], "bbox": list(bbox), "seed": R.SEED, "roads_used": int(len(df))}
    t0 = time.time(); G = red_tc.construir(df, "a pie")
    mask = shapely.contains_xy(poly, G.lng, G.lat)
    res["nodes_in_unit"] = int(mask.sum())
    res["walk"] = R.measures(G, np.random.default_rng(R.SEED), mask); res["walk"]["seconds"] = round(time.time() - t0, 1)
    print(unit, res["walk"], flush=True)
    json.dump(res, open(os.path.join(HERE, f"res_redundancy_NYC_{unit}.json"), "w"), indent=1)

if __name__ == "__main__":
    main(*sys.argv[1:4])
