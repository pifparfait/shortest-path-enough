"""uaa_network.py — build the UAA walk street network of Gran Concepcion from the Geofabrik PBF (chile-250101)
and save it outside the repo.      ~/venv_uaa/bin/python -I uaa_network.py"""
import os
import time

import geopandas as gpd
from shapely.geometry import box
from UrbanAccessAnalyzer.api import AreaOfInterest, StreetNetwork

PBF = os.path.expanduser("~/h-abm-data/chile/chile-250101.osm.pbf")
OUT = os.path.expanduser("~/h-abm-data/chile/uaa_cache")
BBOX = (-73.25, -37.2, -72.75, -36.6)            # same as run_eod.BBOX (minx, miny, maxx, maxy)

if __name__ == "__main__":
    t0 = time.time()
    aoi = AreaOfInterest(gpd.GeoDataFrame(geometry=[box(*BBOX)], crs="EPSG:4326"))
    net = StreetNetwork.from_pbf(PBF, aoi=aoi, network_type="walk", crop_buffer_m=0.0)
    net.save(os.path.join(OUT, "walk"))
    print("walk nodes", net.nodes.height, "directed edges", net.edges.height, "crs", net.crs,
          "km", float(net.edges["length_m"].sum()) / 1000, f"{time.time() - t0:.0f}s", flush=True)
