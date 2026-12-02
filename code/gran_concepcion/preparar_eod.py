"""
preparar_eod.py — Extrae los viajes de la EOD 2015 del Gran Concepción (SECTRA) a un parquet local.

    python preparar_eod.py /ruta/a/BD_EOD_GC.xlsx

Salida: data/eod_viajes.parquet (no se sube al repositorio). Solo viajes de una etapa con
coordenadas de origen y destino; modo según ModoEtapa1 (13 a pie, 3 bici, 1 auto).
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODOS = {13: "a pie", 3: "bici", 1: "auto"}


def coords(s):
    p = s.astype(str).str.split(",", expand=True)
    return pd.to_numeric(p[0], errors="coerce"), pd.to_numeric(p[1], errors="coerce")


def main(xlsx):
    cols = ["Folio", "ordenpersona", "ordenviaje", "Proposito", "ModoEtapa1", "ModoE2",
            "Coord_OrigenViaje", "Zona_OrigenViaje", "Coord_DestinoViaje", "Zona_DestinoViaje",
            "HoraSalida", "TiempoViaje", "Distancia"]
    out = []
    for hoja, dia in (("DATA VIAJE LAB", "laboral"), ("DATA VIAJE FDS", "fin de semana")):
        try:
            v = pd.read_excel(xlsx, sheet_name=hoja, usecols=cols)
        except ValueError as e:
            print(f"{hoja}: {e}"); continue
        v["dia"] = dia
        out.append(v)
    v = pd.concat(out, ignore_index=True)
    n0 = len(v)
    v["olat"], v["olng"] = coords(v.Coord_OrigenViaje)
    v["dlat"], v["dlng"] = coords(v.Coord_DestinoViaje)
    v = v[(v.ModoE2.fillna(0) == 0) & v.ModoEtapa1.isin(MODOS)]
    v = v.dropna(subset=["olat", "olng", "dlat", "dlng"])
    v = v[v.olat.between(-37.4, -36.4) & v.olng.between(-73.4, -72.6) & v.dlat.between(-37.4, -36.4) & v.dlng.between(-73.4, -72.6)]
    v["modo"] = v.ModoEtapa1.map(MODOS)
    v["minutos"] = v.TiempoViaje * 24 * 60
    v = v.rename(columns={"Folio": "hogar", "ordenpersona": "persona", "ordenviaje": "viaje",
                          "Proposito": "proposito", "Zona_OrigenViaje": "ozona", "Zona_DestinoViaje": "dzona",
                          "HoraSalida": "salida", "Distancia": "distancia_eod_m"})
    keep = ["hogar", "persona", "viaje", "dia", "modo", "proposito", "olat", "olng", "dlat", "dlng",
            "ozona", "dzona", "salida", "minutos", "distancia_eod_m"]
    v = v[keep].reset_index(drop=True)
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    v.to_parquet(os.path.join(HERE, "data", "eod_viajes.parquet"))
    print(f"{n0:,} viajes en la EOD; {len(v):,} de una etapa a pie, bici o auto con coordenadas")
    print(v.groupby(["dia", "modo"]).size().unstack())
    print("hogares:", v.hogar.nunique(), "· puntos distintos de origen:", v[["olat", "olng"]].drop_duplicates().shape[0])


if __name__ == "__main__":
    main(sys.argv[1])
