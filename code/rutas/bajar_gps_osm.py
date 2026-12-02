"""
bajar_gps_osm.py — Baja las trazas GPS públicas de OpenStreetMap de una caja, página a página.

    python bajar_gps_osm.py <carpeta> <oeste> <sur> <este> <norte> [max_paginas]

API: https://api.openstreetmap.org/api/0.6/trackpoints (5.000 puntos por página, caja ≤ 0,25 grados²).
Pausa de 1 s entre páginas para no cargar el servidor. Retoma donde lo dejó.
"""
import os
import sys
import time
import urllib.request

URL = "https://api.openstreetmap.org/api/0.6/trackpoints?bbox={w},{s},{e},{n}&page={p}"


def main(out, w, s, e, n, maxp=2000):
    os.makedirs(out, exist_ok=True)
    for p in range(int(maxp)):
        f = os.path.join(out, f"p{p:05d}.gpx")
        if os.path.exists(f):
            continue
        for intento in range(4):
            try:
                req = urllib.request.Request(URL.format(w=w, s=s, e=e, n=n, p=p), headers={"User-Agent": "habm-feynman-research"})
                raw = urllib.request.urlopen(req, timeout=120).read()
                break
            except Exception as ex:
                print("reintento", p, ex, flush=True); time.sleep(5 * 2 ** intento)
        else:
            sys.exit(f"falló la página {p}")
        npts = raw.count(b"<trkpt")
        open(f, "wb").write(raw)
        print(p, npts, flush=True)
        if npts == 0:
            break
        time.sleep(1)


if __name__ == "__main__":
    main(*sys.argv[1:])
