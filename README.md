# When is the shortest path enough?

Code, aggregate results and figures for the paper

> **When is the shortest path enough? An exact path-sum decision engine for agent-based travel demand**
> Parfait Atchade-Adelomou, City Science, MIT Media Lab.

The engine weights every route to every destination by the exponential of minus its generalised cost (a sum over paths, as in randomized shortest paths and the recursive logit). One sparse linear solve per destination gives option values, destination-and-mode choice probabilities, an exact routing policy and expected flows. The paper uses it to audit when summing over routes adds anything over the shortest path, and compares it with large language models used as decision engines.

## Repository layout

| Folder | Contents |
| --- | --- |
| `code/codigo/` | Core engine (`rsp_stable.py`, numerically stable free energy), network building from OpenStreetMap and the Bluebikes (Boston–Cambridge) experiments |
| `code/gran_concepcion/` | Greater Concepción: data preparation, single-mode and joint destination–mode models, rivals, robustness and the walking mechanism analysis |
| `code/twin_cities/` | Twin Cities replication of the joint model and the bounded-rival check |
| `code/seattle/` | Seattle (PSRC) replication |
| `code/barrido/` | θ sweeps, κ table, implausible-speed audits, cleaned refits, multiverse and swap diagnostics, accessibility (tier rival) on cleaned walks |
| `code/llm_costo/` | LLM decision-engine comparison (prompt construction, scoring, identical-trip analysis) |
| `code/paper_figs/` | Figure scripts |
| `results/` | Aggregate results (JSON) written by the scripts above, mirroring the `code/` folders |
| `figures/` | The figures of the paper and its supplement |

Most comments and some file names are in Spanish.

## Data

No survey microdata, LLM prompts or LLM responses are included. To reproduce, obtain:

- **Greater Concepción origin–destination survey 2015** (Encuesta Origen Destino de Viajes 2015, Gran Concepción), from SECTRA, Ministry of Transport and Telecommunications of Chile. Set `EOD_ROOT` to the folder that holds the survey and the zoning files.
- **Twin Cities Travel Behavior Inventory 2023**, Metropolitan Council.
- **Puget Sound Regional Council household travel survey** (2017–2025).
- **Bluebikes trip data**, Boston.
- **OpenStreetMap** extracts for each region.

## LLM runs

The LLM scripts read API keys from environment variables (`ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`, `PARLEY_API_KEY`) or from a local `.env` file that must never be committed. `LLM_BASE_URL` sets the OpenAI-compatible endpoint used for some runs.

## Requirements

Python 3.11+, with numpy, scipy, pandas, pyarrow, geopandas, networkx, osmnx, h3 and matplotlib.

## Licence

Code released under the MIT licence (see `LICENSE`).
