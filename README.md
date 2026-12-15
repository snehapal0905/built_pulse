# Built Pulse – Kerala new-construction detection

Satellite-based detection of new buildings and cleared land in rolling (5–10° slope) villages of Kerala, Nov 2024–Mar 2025 vs Nov 2025–Mar 2026, with a local web platform to review every patch, and village night-light (VIIRS) indicators.

## Parts
| Folder | What |
|---|---|
| `model/` | Ensemble v3 (frozen, cut-off 0.41): `score = (sqrt(RF5 x TS) + ET32) / 2` |
| `pipeline/` | Batch pipeline on Google Earth Engine: village outline -> candidates -> time-series -> v3 score -> village stats |
| `platform/` | Flask + Leaflet web app: district/village tree, before/after slider, new built / cleared layers, night lights, labelling, retrain |
| `runplan/` | Village code lists per batch (Group B `gB*`, Group A `kA*`) |
| `results/` | `Kerala_Built_Results.xlsx` (851 villages) and flagged patches per batch (geojson) |

## Groups
- Group A = 5–7.5° slope -> Logistic regression (Branch A DW rule + L1 score >= 0.50, Branch B infill)
- Group B = 7.5–10° slope -> Random Forest ensemble v3

## Pipeline
```
sh pipeline/run_batch_gee.sh <batch_dir> <codes...>   # no download: everything computed on GEE
sh pipeline/run_batch.sh     <batch_dir> <codes...>   # older: downloads tiles, same result
```
`cand_gee.py` was checked against the download version on 3 villages: same patches (386/386, 157/157), same flags, score difference <= 0.004 (float32 steps reproduced on GEE).

## Platform
```
cd platform && python app.py      # http://127.0.0.1:5050
```
Click a village: boundary, flagged **new built** (red) and **cleared** (orange) patches, total 300 m x 300 m grids, growth % (new built / total grids), night lights 2023–2026, CAGR, trend slope, NL score and rank.
Imagery: Sentinel-2 Nov–Mar seasons 2023–2026 (live GEE tiles, default before = 2025, after = 2026) and Esri Wayback; the Esri capture date is shown and a warning appears when both sides are the same photo.

## Night lights
VIIRS VCMCFG avg_rad, village mean, Jan+Feb average per year; CAGR 2023–26, log-linear trend slope, score = 0.5 x minmax(slope) + 0.5 x minmax(CAGR), rank within 1,352 Kerala villages.

## Notes
- Needs a Google Earth Engine project (`dynamic-baseline` in the code) and local paths set at the top of each script.
- Results are model output; photo-checked precision/recall: Group B ~70% / ~64%.
