"""green.py - per-edge green index from OSM (trees + green polygons). See E6_PROTOCOL.md section 0."""
import gzip
import xml.etree.ElementTree as ET

import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.ops import polygonize, unary_union
from scipy.spatial import cKDTree

LEISURE = {"park", "garden", "nature_reserve"}
LANDUSE = {"forest", "grass", "meadow", "village_green", "recreation_ground"}
NATURAL = {"wood", "grassland"}
TREE_R = 0.015   # km
STEP = 0.010     # km


def is_green(t):
    return t.get("leisure") in LEISURE or t.get("landuse") in LANDUSE or t.get("natural") in NATURAL


def read_osm_green(path, kmfun):
    """Boston: trees (n,2 km) and green polygon (shapely, km coords) from an .osm(.gz) file."""
    nodes, trees, ways, rels = {}, [], {}, []
    op = gzip.open if path.endswith(".gz") else open
    for _, el in ET.iterparse(op(path, "rb")):
        if el.tag == "node":
            la, lo = float(el.get("lat")), float(el.get("lon")); nodes[int(el.get("id"))] = (la, lo)
            if any(t.get("k") == "natural" and t.get("v") == "tree" for t in el.findall("tag")):
                trees.append((la, lo))
        elif el.tag == "way":
            ways[int(el.get("id"))] = ([int(n.get("ref")) for n in el.findall("nd")], {t.get("k"): t.get("v") for t in el.findall("tag")})
        elif el.tag == "relation":
            tags = {t.get("k"): t.get("v") for t in el.findall("tag")}
            if tags.get("type") == "multipolygon" and is_green(tags):
                rels.append([(m.get("ref"), m.get("role")) for m in el.findall("member") if m.get("type") == "way"])
        if el.tag in ("node", "way", "relation"):
            el.clear()

    def line(wid):
        if wid not in ways: return None
        pts = [nodes[n] for n in ways[wid][0] if n in nodes]
        if len(pts) < 2: return None
        a = np.array(pts); return shapely.LineString(kmfun(a[:, 0], a[:, 1]))
    polys, used = [], set()
    for wid, (nds, t) in ways.items():
        if is_green(t) and len(nds) >= 4 and nds[0] == nds[-1] and t.get("area") != "no":
            l = line(wid)
            if l is not None and len(l.coords) >= 4:
                polys.append(Polygon(l.coords).buffer(0))
    for mem in rels:
        outer = [line(int(r)) for r, ro in mem if ro in ("outer", "") and line(int(r)) is not None]
        inner = [line(int(r)) for r, ro in mem if ro == "inner" and line(int(r)) is not None]
        po = list(polygonize(unary_union(outer))) if outer else []
        pi = list(polygonize(unary_union(inner))) if inner else []
        if po:
            g = unary_union(po)
            if pi: g = g.difference(unary_union(pi))
            polys.append(g)
    T = kmfun(np.array([t[0] for t in trees]), np.array([t[1] for t in trees]))
    return T, unary_union(polys), {"trees": len(trees), "polygons": len(polys), "relations": len(rels)}


def read_shp_green(root, bbox, kmfun):
    """Gran Concepción: Geofabrik free shapefile layers."""
    import pyogrio
    tr = pyogrio.read_dataframe(f"{root}/gis_osm_natural_free_1.shp", bbox=bbox, columns=["fclass"])
    tr = tr[tr.fclass == "tree"]
    T = kmfun(tr.geometry.y.values, tr.geometry.x.values)
    ok = LEISURE | LANDUSE | NATURAL
    parts = []
    lu = pyogrio.read_dataframe(f"{root}/gis_osm_landuse_a_free_1.shp", bbox=bbox, columns=["fclass"])
    lu = lu[lu.fclass.isin(ok)]
    po = pyogrio.read_dataframe(f"{root}/gis_osm_pois_a_free_1.shp", bbox=bbox, columns=["fclass"])
    po = po[po.fclass == "park"]
    na = pyogrio.read_dataframe(f"{root}/gis_osm_natural_a_free_1.shp", bbox=bbox, columns=["fclass"])
    na = na[na.fclass.isin(ok)]
    geoms = list(lu.geometry) + list(po.geometry) + list(na.geometry)
    proj = [shapely.transform(g, lambda c: kmfun(c[:, 1], c[:, 0])) for g in geoms]
    return T, unary_union([g.buffer(0) for g in proj]), {"trees": len(T), "polygons": len(proj)}


def edge_green(xy, r, c, trees, union, kind=None):
    """(g, g_tree, g_poly) per directed edge: share of sample points green / tree-covered / in polygon."""
    shapely.prepare(union)
    tt = cKDTree(trees) if len(trees) else None
    a, b = xy[r], xy[c]
    d = np.hypot(*(b - a).T)
    n = np.maximum(1, np.ceil(d / STEP).astype(int))
    eid = np.repeat(np.arange(len(r)), n)
    k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    f = (k + 0.5) / n[eid]
    P = a[eid] + f[:, None] * (b - a)[eid]
    inp = shapely.contains_xy(union, P[:, 0], P[:, 1])
    nt = np.zeros(len(P), bool)
    if tt is not None:
        nt = tt.query(P, k=1, distance_upper_bound=TREE_R)[0] < np.inf
    cnt = np.bincount(eid, minlength=len(r)).astype(float)
    out = [np.bincount(eid, weights=x.astype(float), minlength=len(r)) / cnt for x in (inp | nt, nt, inp)]
    return tuple(out)
