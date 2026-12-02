"""layers.py - green / water / coast layers (km coordinates) and their 5 m rasters with distance masks.
Extends ../verde/green.py (same green definition) with water polygons, waterways, riverbanks, coastline.
Returns for each category lists of shapely polygons (unioned) and lines. Trees are not used."""
import gzip
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize, unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "verde"))
from green import is_green, LEISURE, LANDUSE, NATURAL  # noqa: E402

RES = 0.005          # km: raster resolution (5 m)
RADII = (25.0, 50.0, 100.0)   # m
CATS = ("green", "blue", "any")
WATERWAY_LINES = {"river", "stream", "canal"}


def is_water_area(t):
    return t.get("natural") == "water" or t.get("waterway") == "riverbank"


def read_osm_layers(path, kmfun):
    """Boston: green polygons, water polygons + waterway lines, coastline lines, Charles River geometry (all km)."""
    nodes, ways, rels = {}, {}, []
    op = gzip.open if path.endswith(".gz") else open
    for _, el in ET.iterparse(op(path, "rb")):
        if el.tag == "node":
            nodes[int(el.get("id"))] = (float(el.get("lat")), float(el.get("lon")))
        elif el.tag == "way":
            ways[int(el.get("id"))] = ([int(n.get("ref")) for n in el.findall("nd")], {t.get("k"): t.get("v") for t in el.findall("tag")})
        elif el.tag == "relation":
            tags = {t.get("k"): t.get("v") for t in el.findall("tag")}
            if tags.get("type") in ("multipolygon", "waterway") and (is_green(tags) or is_water_area(tags)):
                rels.append((tags, [(m.get("ref"), m.get("role")) for m in el.findall("member") if m.get("type") == "way"]))
        if el.tag in ("node", "way", "relation"):
            el.clear()

    def line(wid):
        if wid not in ways:
            return None
        pts = [nodes[n] for n in ways[wid][0] if n in nodes]
        if len(pts) < 2:
            return None
        a = np.array(pts)
        return LineString(kmfun(a[:, 0], a[:, 1]))

    out = {"green": ([], []), "water": ([], []), "coast": ([], []), "charles": ([], [])}

    def add(cat, geom, name=None):
        if geom is None or geom.is_empty:
            return
        out[cat][0 if geom.geom_type in ("Polygon", "MultiPolygon") else 1].append(geom)
        if name and "charles river" in name.lower() and cat == "water":
            out["charles"][0 if geom.geom_type in ("Polygon", "MultiPolygon") else 1].append(geom)

    for wid, (nds, t) in ways.items():
        closed = len(nds) >= 4 and nds[0] == nds[-1] and t.get("area") != "no"
        if closed and is_green(t):
            l = line(wid)
            if l is not None and len(l.coords) >= 4:
                add("green", Polygon(l.coords).buffer(0))
        if closed and is_water_area(t):
            l = line(wid)
            if l is not None and len(l.coords) >= 4:
                add("water", Polygon(l.coords).buffer(0), t.get("name"))
        elif t.get("waterway") in WATERWAY_LINES:
            add("water", line(wid), t.get("name"))
        if t.get("natural") == "coastline":
            add("coast", line(wid))
    for tags, mem in rels:
        outer = [l for r, ro in mem if ro in ("outer", "") and (l := line(int(r))) is not None]
        inner = [l for r, ro in mem if ro == "inner" and (l := line(int(r))) is not None]
        po = list(polygonize(unary_union(outer))) if outer else []
        pi = list(polygonize(unary_union(inner))) if inner else []
        if po:
            g = unary_union(po)
            if pi:
                g = g.difference(unary_union(pi))
            if is_green(tags):
                add("green", g)
            if is_water_area(tags):
                add("water", g, tags.get("name"))
    return out


def read_shp_layers(root, bbox, kmfun):
    """Gran Concepción (Geofabrik free shapefiles). No coastline layer exists in this product."""
    import pyogrio
    tf = lambda g: shapely.transform(g, lambda c: kmfun(c[:, 1], c[:, 0]))
    ok = LEISURE | LANDUSE | NATURAL
    out = {"green": ([], []), "water": ([], []), "coast": ([], []), "charles": ([], [])}
    parts = []
    for f, sel in (("landuse_a", lambda d: d.fclass.isin(ok)), ("pois_a", lambda d: d.fclass == "park"), ("natural_a", lambda d: d.fclass.isin(ok))):
        d = pyogrio.read_dataframe(f"{root}/gis_osm_{f}_free_1.shp", bbox=bbox, columns=["fclass"])
        parts += list(d[sel(d)].geometry)
    out["green"][0].extend(tf(g).buffer(0) for g in parts)
    wa = pyogrio.read_dataframe(f"{root}/gis_osm_water_a_free_1.shp", bbox=bbox, columns=["fclass"])
    out["water"][0].extend(tf(g).buffer(0) for g in wa.geometry)
    ww = pyogrio.read_dataframe(f"{root}/gis_osm_waterways_free_1.shp", bbox=bbox, columns=["fclass"])
    ww = ww[ww.fclass.isin(WATERWAY_LINES)]
    out["water"][1].extend(tf(g) for g in ww.geometry)
    return out


def _polys(geoms):
    ps = []
    for g in geoms:
        ps += [p for p in shapely.get_parts(g) if p.geom_type == "Polygon" and not p.is_empty]
    return ps


def rasterize(polys, lines, x0, y0, nx, ny):
    """bool mask (ny, nx) of cells covered by polygons (holes respected) or touched by lines."""
    from PIL import Image, ImageDraw
    img = Image.new("L", (nx, ny), 0)
    dr = ImageDraw.Draw(img)
    px = lambda c: [((x - x0) / RES, (y - y0) / RES) for x, y in c]
    if polys:
        for p in _polys([unary_union(polys)]):
            dr.polygon(px(p.exterior.coords), fill=1)
            for h in p.interiors:
                dr.polygon(px(h.coords), fill=0)
    for g in lines:
        for l in shapely.get_parts(g):
            if l.geom_type == "LineString" and len(l.coords) >= 2:
                dr.line(px(l.coords), fill=1, width=1)
            elif l.geom_type == "Polygon":
                dr.line(px(l.exterior.coords), fill=1, width=1)
    return np.asarray(img, dtype=bool)


def build_masks(layers, bounds):
    """dict {(cat, radius_m): bool mask}, plus grid origin. bounds = (xmin, ymin, xmax, ymax) km."""
    from scipy.ndimage import distance_transform_edt
    x0, y0, x1, y1 = bounds
    nx, ny = int(np.ceil((x1 - x0) / RES)) + 1, int(np.ceil((y1 - y0) / RES)) + 1
    base = {}
    base["green"] = rasterize(layers["green"][0], layers["green"][1], x0, y0, nx, ny)
    blue = rasterize(layers["water"][0] + layers["coast"][0], layers["water"][1] + layers["coast"][1], x0, y0, nx, ny)
    base["blue"] = blue
    base["any"] = base["green"] | blue
    cov = {c: float(base[c].mean()) for c in base}
    masks = {}
    for c in CATS:
        d = distance_transform_edt(~base[c], sampling=RES * 1000.0) if base[c].any() else np.full(base[c].shape, np.inf)
        for r in RADII:
            masks[(c, r)] = d <= r
        del d
    return masks, (x0, y0, nx, ny), cov


def lookup(mask, grid, P):
    """bool per point (km coords) in the raster; outside -> False."""
    x0, y0, nx, ny = grid
    j = np.floor((P[:, 0] - x0) / RES).astype(int); i = np.floor((P[:, 1] - y0) / RES).astype(int)
    ok = (i >= 0) & (i < ny) & (j >= 0) & (j < nx)
    out = np.zeros(len(P), bool)
    out[ok] = mask[i[ok], j[ok]]
    return out
