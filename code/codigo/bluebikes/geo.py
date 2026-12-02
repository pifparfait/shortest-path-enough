"""Geometry of the Charles River and bridges (approximate coordinates, checked against stations)."""
import numpy as np

# Axis of the Charles River (upstream → mouth), approximate lat, lng
RIVER = [
    (42.3640, -71.1900), (42.3660, -71.1720), (42.3700, -71.1560), (42.3714, -71.1420),
    (42.3712, -71.1330), (42.3700, -71.1265), (42.3678, -71.1205), (42.3648, -71.1162),
    (42.3600, -71.1160), (42.3542, -71.1148), (42.3505, -71.1080), (42.3520, -71.1010),
    (42.3540, -71.0930), (42.3570, -71.0850), (42.3605, -71.0780), (42.3640, -71.0730),
    (42.3685, -71.0700), (42.3705, -71.0630), (42.3725, -71.0560),
]
# Bridges over the Charles usable by bike (approximate lat, lng of the center)
BRIDGES = {
    "Eliot": (42.3713, -71.1355), "Anderson (JFK St)": (42.3687, -71.1240),
    "Weeks (peatonal)": (42.3692, -71.1213), "Western Ave": (42.3640, -71.1192),
    "River St": (42.3600, -71.1170), "BU": (42.3510, -71.1103),
    "Harvard (Mass Ave)": (42.3543, -71.0915), "Longfellow": (42.3612, -71.0752),
    "Charles River Dam": (42.3680, -71.0705), "North Washington St": (42.3708, -71.0600),
}
LAT0, LNG0 = 42.36, -71.09
KX = 111.32 * np.cos(np.radians(LAT0)); KY = 111.32


def km(lat, lng):
    return np.column_stack([(np.asarray(lng) - LNG0) * KX, (np.asarray(lat) - LAT0) * KY])


def side_of_river(lat, lng):
    """+1 to the north (Cambridge, Somerville, Charlestown), -1 to the south (Boston, Brookline). Signed distance to the axis."""
    P = km(lat, lng); R = km(*zip(*RIVER))
    best_d = np.full(len(P), np.inf); sign = np.zeros(len(P))
    for a, b in zip(R[:-1], R[1:]):
        ab = b - a; t = np.clip(((P - a) @ ab) / (ab @ ab), 0, 1)
        proj = a + t[:, None] * ab; d = np.linalg.norm(P - proj, axis=1)
        cross = ab[0] * (P[:, 1] - a[1]) - ab[1] * (P[:, 0] - a[0])
        upd = d < best_d; best_d[upd] = d[upd]; sign[upd] = np.sign(cross[upd])
    return sign, best_d
