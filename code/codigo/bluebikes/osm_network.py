"""
osm_network.py — Real bikeable network from an OpenStreetMap extract, without osmnx.

Reads:
  - Overpass JSON (overpass-turbo → Export → "raw OSM data", or the Overpass API), or
  - .osm XML (openstreetmap.org → Export, JOSM, etc.).

Builds a directed graph of intersections:
  - nodes = OSM nodes shared by two or more ways, or way endpoints;
  - edges = road segments between two of those nodes, with their real length (summed haversine);
  - one-way: going against it is allowed as an edge of type "contrasentido" (contraflow) (except oneway:bicycle=no or a
    contraflow bike lane, which are normal two-way); its extra cost is estimated from the data;
  - motorways, stairs, private roads, bicycle=no and sidewalks (footway=sidewalk) are excluded,
    which duplicate the roadway;
  - each edge carries a type: "ciclovía" (cycleway), "tranquila" (quiet), "arterial", "peatonal" (pedestrian) or "contrasentido" (contraflow).
  - the river is not modeled: it is only crossed where OSM has a bridge.

Uso:
    G = load_osm("cambridge_boston.json")
    G.nodes_xy (km), G.r, G.c, G.L (km), G.kind
"""
from __future__ import annotations

import gzip
import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from geo import km

EXCLUDE_HW = {"motorway", "motorway_link", "proposed", "construction", "abandoned", "platform",
              "raceway", "bus_guideway", "elevator", "corridor", "steps", "escape", "services",
              "rest_area", "bus_stop", "razed", "disused"}
ARTERIAL = {"trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link"}
QUIET = {"tertiary", "tertiary_link", "residential", "living_street", "unclassified", "service",
         "road", "track"}
PEDESTRIAN = {"footway", "pedestrian", "path", "bridleway"}
CYCLE_TAGS = ("cycleway", "cycleway:left", "cycleway:right", "cycleway:both")


def _open(path):
    return gzip.open(path, "rb") if path.endswith(".gz") else open(path, "rb")


def _read(path):
    if path.endswith(".json") or path.endswith(".json.gz"):
        data = json.load(_open(path))
        els = data["elements"]
        nodes = {e["id"]: (e["lat"], e["lon"]) for e in els if e["type"] == "node"}
        ways = [(e["nodes"], e.get("tags", {})) for e in els if e["type"] == "way"]
        return nodes, ways
    nodes, ways = {}, []
    for _, el in ET.iterparse(_open(path)):
        if el.tag == "node":
            nodes[int(el.get("id"))] = (float(el.get("lat")), float(el.get("lon")))
        elif el.tag == "way":
            nds = [int(n.get("ref")) for n in el.findall("nd")]
            tags = {t.get("k"): t.get("v") for t in el.findall("tag")}
            ways.append((nds, tags))
        if el.tag in ("node", "way", "relation"):
            el.clear()
    return nodes, ways


def usable(tags):
    hw = tags.get("highway")
    if hw is None or hw in EXCLUDE_HW:
        return False
    if tags.get("access") in ("private", "no") and tags.get("bicycle") not in ("yes", "designated", "permissive"):
        return False
    if tags.get("bicycle") in ("no", "dismount") and hw not in PEDESTRIAN:
        return False
    if tags.get("bicycle") == "no":
        return False
    if hw == "footway" and tags.get("footway") in ("sidewalk", "crossing"):
        return False
    if tags.get("area") == "yes":
        return False
    return True


def kind_of(tags):
    hw = tags["highway"]
    if hw == "cycleway" or tags.get("bicycle") == "designated":
        return "ciclovía"
    if any(tags.get(k, "no") not in ("no", "none", "separate", "shared_lane") for k in CYCLE_TAGS):
        return "ciclovía"
    if hw in ARTERIAL:
        return "arterial"
    if hw in PEDESTRIAN:
        return "peatonal"
    return "tranquila"


def direction(tags):
    """+1 only in the direction of the way, -1 only against it, 0 both (for bikes)."""
    if tags.get("oneway:bicycle") == "no":
        return 0
    if any(str(tags.get(k, "")).startswith("opposite") for k in CYCLE_TAGS):
        return 0
    if tags.get("cycleway:left:oneway") == "no" or tags.get("cycleway:right:oneway") == "no":
        return 0
    ow = tags.get("oneway", "no")
    if tags.get("junction") == "roundabout" and ow == "no":
        ow = "yes"
    return {"yes": 1, "true": 1, "1": 1, "-1": -1}.get(ow, 0)


def _hav(a, b):
    la1, lo1 = np.radians(a); la2, lo2 = np.radians(b)
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(h))


@dataclass
class Network:
    lat: np.ndarray
    lng: np.ndarray
    xy: np.ndarray        # km (same projection as geo.km)
    r: np.ndarray
    c: np.ndarray
    L: np.ndarray         # km
    kind: np.ndarray      # road type per edge
    bridge: np.ndarray    # edge on a bridge
    info: dict

    @property
    def n(self):
        return len(self.lat)

    def net(self, mult=None):
        """(r, c, cost) with cost = length × multiplier by road type."""
        if not mult:
            return self.r, self.c, self.L
        m = np.array([mult.get(k, 1.0) for k in self.kind])
        return self.r, self.c, self.L * m


def load_osm(path, box=None):
    nodes, ways = _read(path)
    ways = [(nds, t) for nds, t in ways if usable(t) and len(nds) >= 2]
    ways = [([n for n in nds if n in nodes], t) for nds, t in ways]
    ways = [(nds, t) for nds, t in ways if len(nds) >= 2]
    if box is not None:
        def inside(n):
            la, lo = nodes[n]
            return box["lat"][0] <= la <= box["lat"][1] and box["lng"][0] <= lo <= box["lng"][1]
        ways = [(nds, t) for nds, t in ways if any(inside(n) for n in nds)]

    use = {}
    for nds, _ in ways:
        for n in nds:
            use[n] = use.get(n, 0) + 1
        use[nds[0]] += 1; use[nds[-1]] += 1          # endpoints are always graph nodes
    keynode = {n for n, k in use.items() if k >= 2}

    idx, R, C, L, K, B = {}, [], [], [], [], []

    def nid(n):
        if n not in idx:
            idx[n] = len(idx)
        return idx[n]

    for nds, t in ways:
        k, d, br = kind_of(t), direction(t), t.get("bridge") not in (None, "no")
        start, acc = nds[0], 0.0
        for a, b in zip(nds[:-1], nds[1:]):
            acc += _hav(nodes[a], nodes[b])
            if b in keynode:
                if start != b and acc > 0:
                    i, j = nid(start), nid(b)
                    # against the one-way direction: edge of type "contrasentido" (contraflow; estimated extra cost)
                    R.append(i); C.append(j); L.append(acc + (1e-9 if d < 0 else 0)); K.append(k if d >= 0 else "contrasentido"); B.append(br)
                    R.append(j); C.append(i); L.append(acc + (1e-9 if d > 0 else 0)); K.append(k if d <= 0 else "contrasentido"); B.append(br)
                start, acc = b, 0.0

    R, C, L, K, B = map(np.array, (R, C, L, K, B))
    inv = np.empty(len(idx), dtype=np.int64)
    for osm_id, i in idx.items():
        inv[i] = osm_id
    lat = np.array([nodes[o][0] for o in inv]); lng = np.array([nodes[o][1] for o in inv])

    # largest strongly connected component (you can go and come back)
    n = len(idx)
    M = sp.csr_matrix((np.ones(len(R)), (R, C)), shape=(n, n))
    _, lab = connected_components(M, directed=True, connection="strong")
    big = np.bincount(lab).argmax()
    keep = lab == big
    new = -np.ones(n, dtype=int); new[keep] = np.arange(keep.sum())
    e = keep[R] & keep[C]
    R, C, L, K, B = new[R[e]], new[C[e]], L[e], K[e], B[e]
    lat, lng = lat[keep], lng[keep]

    # merge parallel edges (same pair): keep the shortest
    order = np.lexsort((L, C, R))
    R, C, L, K, B = R[order], C[order], L[order], K[order], B[order]
    first = np.ones(len(R), bool); first[1:] = (R[1:] != R[:-1]) | (C[1:] != C[:-1])
    R, C, L, K, B = R[first], C[first], L[first], K[first], B[first]
    selfloop = R != C
    R, C, L, K, B = R[selfloop], C[selfloop], L[selfloop], K[selfloop], B[selfloop]

    info = {"vias_osm_usadas": len(ways), "nodos": int(len(lat)), "aristas_dirigidas": int(len(R)),
            "km_red": float(L.sum() / 2), "aristas_puente": int(B.sum()),
            "km_por_tipo": {k: float(L[K == k].sum() / 2) for k in np.unique(K)}}
    return Network(lat, lng, km(lat, lng), R, C, L, K, B, info)
