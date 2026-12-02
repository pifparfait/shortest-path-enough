"""
red_concepcion.py — Red de calles del Twin Cities (Hennepin + Ramsey) por modo, desde el shapefile de OSM de Geofabrik.

Misma lógica que codigo/bluebikes/osm_network.py (nodos = vértices compartidos por dos o más vías o
extremos, aristas con su longitud real, componente fuertemente conexa mayor, el río solo se cruza
donde OSM tiene puente), con tres redes:

  a pie : todas las vías salvo autopistas; sin sentido único.
  bici  : sin autopistas ni escaleras; ir contra un sentido único es una arista "contrasentido".
  auto  : sin vías peatonales, ciclovías, senderos, huellas ni escaleras; sentido único obligatorio.

Tipos de arista por modo (para el coste por tipo de vía):
  a pie : arterial / peatonal / tranquila
  bici  : ciclovía / arterial / peatonal / tranquila / contrasentido
  auto  : autopista / arterial / tranquila
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

LAT0, LNG0 = 45.0, -93.3   # Twin Cities (E2B); local equirectangular projection
KX = 111.32 * np.cos(np.radians(LAT0)); KY = 111.32

MOTORWAY = {"motorway", "motorway_link"}
TRUNK = {"trunk", "trunk_link"}
ARTERIAL = {"primary", "primary_link", "secondary", "secondary_link"}
PEDESTRIAN = {"footway", "pedestrian", "path", "bridleway", "steps"}
TRACK = {"track", "track_grade1", "track_grade2", "track_grade3", "track_grade4", "track_grade5"}
NO_CAR = PEDESTRIAN | TRACK | {"cycleway", "busway", "unknown"}


def km(lat, lng):
    return np.column_stack([(np.asarray(lng) - LNG0) * KX, (np.asarray(lat) - LAT0) * KY])


def regla(modo, fclass, oneway):
    """(usable, tipo, sentido) para una vía. sentido: +1 solo hacia delante, -1 solo hacia atrás, 0 ambos."""
    ow = {"F": 1, "T": -1}.get(oneway, 0)
    if modo == "a pie":
        if fclass in MOTORWAY:
            return False, None, 0
        k = "arterial" if fclass in ARTERIAL | TRUNK else "peatonal" if fclass in PEDESTRIAN | {"living_street"} else "tranquila"
        return True, k, 0
    if modo == "bici":
        if fclass in MOTORWAY or fclass == "steps":
            return False, None, 0
        k = ("ciclovía" if fclass == "cycleway" else "arterial" if fclass in ARTERIAL | TRUNK
             else "peatonal" if fclass in PEDESTRIAN else "tranquila")
        return True, k, ow
    if modo == "auto":
        if fclass in NO_CAR:
            return False, None, 0
        k = "autopista" if fclass in MOTORWAY | TRUNK else "arterial" if fclass in ARTERIAL else "tranquila"
        return True, k, ow
    raise ValueError(modo)


@dataclass
class Network:
    lat: np.ndarray
    lng: np.ndarray
    xy: np.ndarray
    r: np.ndarray
    c: np.ndarray
    L: np.ndarray
    kind: np.ndarray
    bridge: np.ndarray
    info: dict

    @property
    def n(self):
        return len(self.lat)

    def net(self, mult=None):
        if not mult:
            return self.r, self.c, self.L
        m = np.array([mult.get(k, 1.0) for k in self.kind])
        return self.r, self.c, self.L * m


def _read_shp_pure_python(shp, bbox, columns=None):
    """pure-python replacement for pyogrio.read_dataframe (pyogrio is not installed in .venv_hABM): polylines + dbf attrs, envelope-intersects-bbox filter"""
    import struct, pandas as pd
    from shapely.geometry import LineString, MultiLineString
    base = shp[:-4]; fields = []
    with open(base + ".dbf", "rb") as f:
        h = f.read(32); nrec = struct.unpack("<I", h[4:8])[0]; hl, rl = struct.unpack("<HH", h[8:12])
        off = 1
        while True:
            fd = f.read(32)
            if fd[0] == 0x0D: break
            name = fd[:11].split(b"\x00")[0].decode(); ln = fd[16]; fields.append((name, off, ln)); off += ln
        f.seek(hl); raw = f.read(rl * nrec)
    want = {c: [x for x in fields if x[0] == c][0] for c in ["fclass", "oneway", "bridge"]}
    xmin, ymin, xmax, ymax = bbox; rows = {"fclass": [], "oneway": [], "bridge": []}; geoms = []
    with open(shp, "rb") as f:
        f.seek(100); i = 0
        while True:
            rh = f.read(8)
            if len(rh) < 8: break
            clen = struct.unpack(">i", rh[4:])[0] * 2; body = f.read(clen)
            st = struct.unpack("<i", body[:4])[0]
            if st == 3:
                bx0, by0, bx1, by1 = struct.unpack("<4d", body[4:36])
                if not (bx1 < xmin or bx0 > xmax or by1 < ymin or by0 > ymax):
                    npart, npt = struct.unpack("<2i", body[36:44])
                    parts = list(struct.unpack(f"<{npart}i", body[44:44 + 4 * npart])) + [npt]
                    pts = np.frombuffer(body, "<f8", count=2 * npt, offset=44 + 4 * npart).reshape(npt, 2)
                    rec = raw[i * rl:(i + 1) * rl]
                    for k in range(npart):
                        if parts[k + 1] - parts[k] >= 2:   # multi-part records are split into one row per part
                            geoms.append(LineString(pts[parts[k]:parts[k + 1]]))
                            for c, (nm, o, ln) in want.items(): rows[c].append(rec[o:o + ln].decode("utf8", "ignore").strip())
            i += 1
    df = pd.DataFrame(rows); df["geometry"] = pd.Series(geoms, dtype=object).values
    return df


def leer_vias(shp, bbox):
    try:
        import pyogrio
        return pyogrio.read_dataframe(shp, bbox=bbox, columns=["fclass", "oneway", "bridge"])
    except ImportError:      # pyogrio not installed: pure-python shapefile reader (same envelope-intersects-bbox filter)
        return _read_shp_pure_python(shp, bbox)


def construir(df, modo):
    vias = []
    for g, f, o, b in zip(df.geometry.values, df.fclass.values, df.oneway.values, df.bridge.values):
        ok, k, d = regla(modo, f, o)
        if ok:
            xy = np.asarray(g.coords)  # (lng, lat)
            if len(xy) >= 2:
                vias.append((np.round(xy, 7), k, d, b == "T"))
    use = {}
    for xy, *_ in vias:
        for p in map(tuple, xy):
            use[p] = use.get(p, 0) + 1
        use[tuple(xy[0])] += 1; use[tuple(xy[-1])] += 1
    idx, R, C, L, K, B = {}, [], [], [], [], []

    def nid(p):
        if p not in idx:
            idx[p] = len(idx)
        return idx[p]

    def hav(a, b):
        lo1, la1 = np.radians(a); lo2, la2 = np.radians(b)
        h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
        return 2 * 6371.0088 * np.arcsin(np.sqrt(h))

    for xy, k, d, br in vias:
        pts = list(map(tuple, xy))
        start, acc = pts[0], 0.0
        for a, b in zip(pts[:-1], pts[1:]):
            acc += hav(a, b)
            if use[b] >= 2:
                if start != b and acc > 0:
                    i, j = nid(start), nid(b)
                    if modo == "auto":
                        if d >= 0:
                            R.append(i); C.append(j); L.append(acc); K.append(k); B.append(br)
                        if d <= 0:
                            R.append(j); C.append(i); L.append(acc); K.append(k); B.append(br)
                    else:
                        R.append(i); C.append(j); L.append(acc); K.append(k if d >= 0 else "contrasentido"); B.append(br)
                        R.append(j); C.append(i); L.append(acc); K.append(k if d <= 0 else "contrasentido"); B.append(br)
                start, acc = b, 0.0
    R, C, L, K, B = map(np.array, (R, C, L, K, B))
    pts = np.array(list(idx.keys()))
    lng, lat = pts[:, 0], pts[:, 1]
    n = len(idx)
    M = sp.csr_matrix((np.ones(len(R)), (R, C)), shape=(n, n))
    _, lab = connected_components(M, directed=True, connection="strong")
    keep = lab == np.bincount(lab).argmax()
    new = -np.ones(n, dtype=int); new[keep] = np.arange(keep.sum())
    e = keep[R] & keep[C]
    R, C, L, K, B = new[R[e]], new[C[e]], L[e], K[e], B[e]
    lat, lng = lat[keep], lng[keep]
    order = np.lexsort((L, C, R))
    R, C, L, K, B = R[order], C[order], L[order], K[order], B[order]
    first = np.ones(len(R), bool); first[1:] = (R[1:] != R[:-1]) | (C[1:] != C[:-1])
    m = first & (R != C)
    R, C, L, K, B = R[m], C[m], L[m], K[m], B[m]
    info = {"modo": modo, "vias_usadas": len(vias), "nodos": int(len(lat)), "aristas_dirigidas": int(len(R)),
            "km_aristas_dirigidas": float(L.sum()), "aristas_puente": int(B.sum()),
            "km_por_tipo_dirigido": {k: float(L[K == k].sum()) for k in np.unique(K)}}
    return Network(lat, lng, km(lat, lng), R, C, L, K, B, info)


if __name__ == "__main__":
    import json
    shp = sys.argv[1]
    df = leer_vias(shp, (-73.25, -37.2, -72.75, -36.6))
    for modo in ("a pie", "bici", "auto"):
        print(json.dumps(construir(df, modo).info, ensure_ascii=False))
