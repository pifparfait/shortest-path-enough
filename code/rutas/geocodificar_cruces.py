"""Coordenadas de los cruces Miovision a partir de los nombres de calle en el extracto OSM."""
import gzip, json, re, sys
import xml.etree.ElementTree as ET
from collections import defaultdict

osm, conteos, out = sys.argv[1:4]
ABBR = {"st": "street", "ave": "avenue", "n.": "north", "pkwy": "parkway", "rd": "road"}


def norm(s):
    s = s.lower().replace(".", ". ").replace("  ", " ")
    w = [ABBR.get(x, x) for x in s.split()]
    return " ".join(w).replace(". ", " ").strip()


nodes, street_nodes = {}, defaultdict(set)
for _, el in ET.iterparse(gzip.open(osm)):
    if el.tag == "node":
        nodes[int(el.get("id"))] = (float(el.get("lat")), float(el.get("lon")))
    elif el.tag == "way":
        t = {x.get("k"): x.get("v") for x in el.findall("tag")}
        if "highway" in t and "name" in t:
            for x in el.findall("nd"):
                street_nodes[norm(t["name"])].add(int(x.get("ref")))
    if el.tag in ("node", "way", "relation"):
        el.clear()
res = {}
for name in sorted({d["intersection"] for d in json.load(open(conteos))}):
    parts = re.split(r" and | at ", name)
    sets = []
    for p in parts:
        alts = [q.strip() for q in p.split(" and ")]
        s = set()
        for q in re.split(r",|\band\b", p):
            s |= street_nodes.get(norm(q.strip()), set())
        sets.append(s)
    common = set.intersection(*sets) if all(sets) else set()
    if common:
        pts = [nodes[n] for n in common if n in nodes]
        lat = sum(p[0] for p in pts) / len(pts); lng = sum(p[1] for p in pts) / len(pts)
        res[name] = {"lat": lat, "lng": lng, "nodos_osm": len(pts)}
    else:
        res[name] = None
    print(name, res[name])
json.dump(res, open(out, "w"), indent=1)
