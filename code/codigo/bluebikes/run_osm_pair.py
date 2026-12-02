"""Runs a single pair of months (to launch both in parallel): python run_osm_pair.py osm.osm.gz 202607 202608 "label" output.json"""
import json, sys, numpy as np
import run_osm as R
from osm_network import load_osm
G = load_osm(sys.argv[1])
r = R.run(G, sys.argv[2], sys.argv[3], sys.argv[4]); R.show(r)
json.dump({"red": G.info, "resultado": r}, open(sys.argv[5], "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=str)
