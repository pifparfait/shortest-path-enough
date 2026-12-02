# Validation with Bluebikes (Boston–Cambridge)

Does the path integral explain where real cyclists go and how long they take better than the
straight line or the shortest path? Data: Bluebikes trips of July 2024, July 2026 and August 2026
(s3.amazonaws.com/hubway-data). Fit on one month, evaluate on another.

## Files

| File | What it does |
| --- | --- |
| `bluebikes_model.py` | Trip loading, 200 m hexagonal grid with the Charles River as a barrier, distances, destination-constrained destination model, tests A (times) and B (destinations) |
| `geo.py` | Approximate Charles River axis and bridges; `km()` and `side_of_river()` |
| `bootstrap.py` | 95 % CI by bootstrap over origin stations (grid) |
| `osm_network.py` | Real bikeable network from an OSM extract (Overpass JSON, `.osm` or `.osm.gz`), without osmnx |
| `run_osm.py` | Repeats everything on the OSM network, adds models with a cost by road type, bootstrap and placebo test |
| `run_osm_pair.py` | Runs a single pair of months (to launch both in parallel) |
| `figura_osm.py` | OSM results figure |

## Running

```bash
pip install numpy scipy pandas matplotlib
# data/: 202407-, 202607-, 202608-bluebikes-tripdata.csv and osm.osm.gz
python bluebikes_model.py && python bootstrap.py          # grid
python run_osm_pair.py data/osm.osm.gz 202607 202608 "July 2026 → August 2026" res_osm_2026.json
PLACEBO=0 python run_osm_pair.py data/osm.osm.gz 202407 202608 "July 2024 → August 2026" res_osm_2024.json
python figura_osm.py
```

The OSM extract came from extract.bbbike.org (lng −71.1748 to −71.0252; lat 42.3249 to 42.4001;
format *OSM XML gzip'd*). Overpass was overloaded. With 2 cores, the variant with road types and
10 placebos takes about 40 minutes.

## OSM network details

- Excludes motorways, stairs, private roads, `bicycle=no` and sidewalks (`footway=sidewalk`).
- Edge types: cycleway, quiet, arterial, pedestrian, contraflow (going against a one-way street)
  and connector (station to intersection).
- Each station is its own node joined to the intersections within 60 m. Attaching it to a single
  node produced absurd detours.
- The river is not drawn: it is only crossed where OSM has a bridge.

The results are in `01_ESTADO_DEL_PROYECTO.md`.
