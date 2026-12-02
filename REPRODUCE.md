# Reproducing the tables and figures

Numbering follows the 12-page manuscript and its supplement as of 2 December 2026. Paths are relative to the repository root: `code/` holds scripts, `results/` the aggregate files they wrote. Scripts were written to run with results beside them (some from a common folder holding the sub-folders of `code/`), so copy a stored result next to its script, or run the script that writes it, before running a figure script.

## Data preparation

| Output | Script | Raw input (not distributed) |
| --- | --- | --- |
| `eod_viajes.parquet` | `code/gran_concepcion/preparar_eod.py BD_EOD_GC.xlsx` | Gran Concepción OD survey 2015 |
| `tbi_viajes.parquet`, Twin Cities `zonas.parquet` | `code/twin_cities/prep_tbi.py` | `data/confirmatory/tbi_2023/5_trip.csv`; TIGER/Line 2020 `tl_2020_27_bg` |
| `psrc_viajes.parquet`, Seattle `zonas.parquet` | `code/seattle/prep_psrc.py` | `data/confirmatory/psrc_2017_2023/trips.csv`; TIGER/Line 2020 `tl_2020_53_tract` |

On 2 December 2026 all five tables were regenerated from the raw files and were identical to those used for the results (shape, column types, row order and a hash of the sorted content). Both TIGER shapefiles go in `code/twin_cities/data/tiger/`.

## Main paper

| Item | Script | Result file |
| --- | --- | --- |
| Table 1, panel A | `code/review_r5/e3_ext.py`, `e5_more_llms.py`, `e3_noninferiority.py` | `results/review_r5/e3*.json`, `e5_more_llms.json` |
| Table 1, panel B | `code/llm_costo/llm_identical.py` | `results/llm_costo/out/identical_{conc,tc}.json` |
| Table 2 | `code/barrido/us_walk_spmode.py <city> strict` | `results/barrido/us_walk_spmode_{conc,tc,seattle}_strict.json`, `us_walk_spmode.json` |
| Table 3 | `code/gran_concepcion/run_eod_uaa.py` (all trips), `code/barrido/run_uaa_clean.py` (clean walks) | `results/gran_concepcion/res_eod_uaa.json`, `results/barrido/res_uaa_clean.json` |
| Figure 1 | `code/paper_figs/make_fig1_v4.py` (values typed into the script) | values of Table 1 |
| Figure 2 | `code/agents_scale/run_e9.py`, then `code/paper_figs/make_readable_figs.py` | `results/agents_scale/res_e9.json` |
| Figure 3 | `code/paper_figs/make_fig2_main_spec.py` | `results/barrido/us_walk_spmode.json` |
| Figure 4 | `code/paper_figs/make_figures_clean.py` (via `make_readable_figs.py`) | `results/barrido/profile_walk_conc.json`, `res_k1_theta_conc.json`, `results/gran_concepcion/res_eod_e2.json` |

## Supplement: tables

| Table | Script | Result file |
| --- | --- | --- |
| B1 | `code/gran_concepcion/run_eod_e2*.py`, `code/twin_cities/run_eod_e2b*.py`, `code/seattle/run_eod_e2c.py` | `results/gran_concepcion/res_eod_e2*.json`, `res_k1_amended.json`, `results/twin_cities/`, `results/seattle/res_e2c.json` |
| B2 | `code/gran_concepcion/e7_mecanismo_pie.py` | `results/gran_concepcion/res_e7_mecanismo_pie.json` |
| B3, B4 | `code/heterogeneity_surveys/run_e8a.py`, `run_e8b.py`, `analyze_e8*.py` | `results/heterogeneity_surveys/res_e8*.json` |
| B5 | `code/rutas/r1_conteos.py`, `r2_gps.py` | `results/rutas/r1_resultados.json`, `r2_*.json` (differences are the subtraction of the two columns) |
| B6 | `code/verde/e6a_build.py`, `e6a_analyze.py` | `results/verde/res_e6a*.json` |
| B7 | `code/llm_costo/llm_vs_feynman.py`, `llm_vs_feynman_tc.py`, `jev_baseline.py` | `results/llm_costo/out/results*.json` |
| B8 | `code/agents_scale/run_e9.py` | `results/agents_scale/res_e9.json` (route time = walk + bike + car) |
| B9 | `code/codigo/prototipo/benchmark.py` | `results/codigo/prototipo/resultados_benchmark.json` |
| B10 | `code/gran_concepcion/run_eod_uaa.py` | `results/gran_concepcion/res_eod_uaa.json` |
| B11 | `code/barrido/k1_theta_check.py` (US cities), `code/gran_concepcion/run_k1_amended.py` (Concepción) | `results/barrido/res_k1_theta_{tc,seattle}.json`, `results/gran_concepcion/res_k1_amended.json` |
| B12 | `code/barrido/k1_kappa_check.py` | `results/barrido/res_k1_kappa_*.json`, `KAPPA_TABLE.md` |
| B13 | `code/barrido/multiverse_k1.py` | `results/barrido/MULTIVERSE_K1.json` and the model result files |
| B14, B16 | `code/barrido/refit_clean.py <city> <rule>` | `results/barrido/res_refit_clean_*.json`, `res_refit_no_implausible.json` |
| B15 | as B1; `code/twin_cities/run_tc_bounded.py` | `results/gran_concepcion/`, `results/twin_cities/`, `results/seattle/` |

## Supplement: figures (PNG files in `figures/`; file numbers differ from the supplement's)

| Figure | File | Script | Input |
| --- | --- | --- | --- |
| B1 | `FigB1_theta_by_purpose.png` | `paper_figs/make_figures_v3g.py` (via `make_readable_figs.py`) | `results/heterogeneity_surveys/res_e8.json` |
| B2 | `FigB2_green_placebos.png` | `rutas_verde/figures.py` (`fig_placebo`) | `results/rutas_verde/results/placebos.json`, `testA.json` |
| 5 | `Fig5_route_choice.png` | `paper_figs/make_figures_v3g.py` | values typed into the script (Table B5) |
| 6 | `Fig6_green_detours.png` | `paper_figs/make_figures_v3g.py` | values typed into the script (`results/rutas_verde/RESULTS.md`) |
| 7 | `Fig10_accessibility_tiers.png` | `paper_figs/make_fig_uaa.py` | `results/paper_figs/res_eod_uaa_copy.json` |
| 8 | `Fig11_access_map_clean.png` | `paper_figs/recompute_pi256.py`, `fig11_clean.py` | `results/barrido/res_uaa_clean.json`; needs a regenerated impedance matrix and OpenStreetMap points of interest |
| 9 | `Fig3_gain_by_trip_length.png` | `paper_figs/make_figures_v3g.py` | `results/gran_concepcion/res_e7_mecanismo_pie.json` |
| 10 | `Fig7_segments.png` | `paper_figs/make_figures_v3g.py` | `results/heterogeneity_surveys/res_e8.json` |
| 11 | `Fig8_bikeshare_user_types.png` | `paper_figs/make_figures_v3g.py` | `results/codigo/bluebikes/res_heterogeneity.json` |

## Appendices without their own table

B.10 audit: `code/barrido/audit_gt5km*.py`, `results/barrido/AUDIT_GT5KM.md`. B.12: `code/nyc_k1/`, `code/redundancy/`, `results/redundancy/`. B.16: `code/review_r5/` (`e1_cycles.py`, `e2_baselines.py`, `f2_cch.py`). B.17: `code/review_r6/`, `code/review_r7/` and their `results/` folders. Clean-clone check: `results/review_r6/REPRO_CLEAN_CLONE.md`.

## Known gaps

- Table B15, "Walk, against the plain shortest path" for the Twin Cities (−0.136, bounded rival): no stored result file holds this value.
- Table B1, Seattle, common minus per-mode attractiveness (plain/penalised block): one lower limit is stored as −0.1335 (−0.133 to three decimals), printed as −0.134.
- Figures 1, 5 and 6 are drawn from values typed into the scripts, not read from result files.
- The experiments added to the repository during this audit (agents at scale, heterogeneity, routes, green space, synthetic benchmark, accessibility) have not been re-run from a clean clone; only their stored numbers were compared with the supplement.
- `code/codigo/concepcion/concepcion_model.py`, an early prototype not used by any table above, imports a module `georef` that is not available.
- Matrices (`*.npy`), caches and trip-level files are not distributed; the scripts regenerate them from the raw data.
