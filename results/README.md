# Results

- `Kerala_Built_Results.xlsx`: per village. New built and cleared are counted as flagged patches.
- `Kerala_Built_300m2.xlsx`: the same, with new built and cleared counted in uniform 300 m² units (area ÷ 300 m²).

## Flagged patches (geojson, one feature per flagged patch)

| Folder | Model | Villages | Files |
|---|---|---|---|
| `groupA_logistic_regression/` | Logistic regression (5–7.5°) | 371 | kA01–kA19 |
| `groupB_rf_ensemble_v3/` | Random Forest ensemble v3 (7.5–10°) | 248 | gB01–gB12 + `groupB_other` (14 villages run outside the gB batches) |
| `hilly_rf_ensemble_v3/` | Random Forest ensemble v3 (≥10°) | 232 | `hilly_flagged.geojson` |

### Properties of the Random Forest ensemble v3 files

| Property | Meaning |
|---|---|
| `id` | Patch id |
| `village_code`, `village`, `district`, `group` | Village details |
| `score` | Final score; flagged when ≥ 0.41 |
| `rf5`, `ts`, `et32` | The three model scores |
| `change_type` | `new_built` or `cleared` |
| `model_type` | The raw type from the model; `barren_to_built` is counted as `new_built` |
| `area_m2` | Patch area in m² |
| `lon`, `lat` | Patch centre |

Totals match `platform/data/village_results.csv`: 480 villages, 12,577 new built and 9,296 cleared patches.
