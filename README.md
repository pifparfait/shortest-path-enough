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
| `code/agents_scale/` | A million simulated agents against the exact solution |
| `code/heterogeneity_surveys/` | Segment-specific parameters and θ by trip purpose |
| `code/rutas/`, `code/verde/`, `code/rutas_verde/` | Route choice, turning counts and green-space tests |
| `code/codigo/prototipo/` | Synthetic benchmark |
| `code/review_r7/` | Review round 7: walking-conditional equivalence, parse failures, route dispersion fitted on GPS routes |
| `code/review_r5/` | Review round 5: LLM comparison on ~300 trips per city, option-order and permutation tests, extra models, learning curve with regularised destination attractiveness, probability-floor sensitivity, route-cycle statistics and computational baselines (engine, Dijkstra, per-agent recursive logit, detours, contraction hierarchies) |
| `code/review_r6/` | Review round 6: nested shortest-path rival check, decomposition of the Table 2 contrasts into mode and destination parts, equivalence (TOST) test, cleaning rule that does not use network distances, exact optimal-route comparator F_opt with its unit test |
| `code/nyc_k1/`, `code/redundancy/` | New York pre-registered test (Manhattan, Brooklyn); see `results/redundancy/` for the frozen prediction and the outcome |
| `results/` | Aggregate results (JSON, Markdown reports) written by the scripts above, mirroring the `code/` folders |
| `figures/` | The figures of the paper and its supplement |

Most comments and some file names are in Spanish.

The scripts in `code/review_r5/` and `code/review_r6/` are the exact versions that produced the reports in `results/review_r5/` and `results/review_r6/`. They locate sibling folders through paths relative to `code/` (for example `code/gran_concepcion`), and read stored aggregate results and local data from the places named in the script headers (`EOD_ROOT`, `CONC_ROADS_SHP`, `MATS_DIR`, `R6MATS`, `R5_CACHE`). Walking impedance matrices (`*.npy`) are not included; `code/review_r6/r6_mats.py` and `code/paper_figs/recompute_pi256.py` regenerate the ones that were stored in temporary folders.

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

Python 3.13.3 with the pinned versions in `requirements.txt` (optional extras in `requirements-optional.txt`):

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

`REPRODUCE.md` maps every table and figure of the paper and its supplement to the script and result file behind it, and lists the known gaps.

## Licence

Code released under the MIT licence (see `LICENSE`).
