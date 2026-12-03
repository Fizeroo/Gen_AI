# Section 6 summit-success dataset

The September 22, 2020 TidyTuesday release of the Himalayan Database draws on Elizabeth Hawley’s expedition archives and covers 1905 through spring 2019. The upstream data dictionary defines success relative to the expedition’s objective, which can be a main peak or a sub-peak. [TidyTuesday release and data dictionary](https://github.com/rfordatascience/tidytuesday/tree/main/data/2020/2020-09-22)

| Local input | Rows | SHA-256 |
| --- | ---: | --- |
| `members.csv` | 76,519 | `733b25c4bc7ea865e6bd12cd5dc51df57fb8bfbfa4348650c62262680589a0c1` |
| `peaks.csv` | 468 | `8515d9d239647b1912846ddfe1ce61e4901920c621004a40d0d7eb17be5bb890` |

The upstream database has its own terms of use. The team’s source packet records that redistribution permission has yet to be established. The raw CSVs stay outside this worktree. [Himalayan Database guide linked by the team](https://www.himalayandatabase.org/downloads/Himalayan%20Database%20Guide.pdf)

## Population and evaluation

- The unit is an expedition member record. Exclude hired staff, join peak heights by peak ID, and omit records with missing peak height or sex or an unknown season. Fill missing role with `Unknown`. The resulting 60,775 rows split into 48,790 training and 11,985 test rows.
- Inputs are peak height, season, age, recorded sex, recorded supplemental oxygen use, and expedition role. The target is the member’s recorded summit success. Expedition ID is used only for the split. Injury, death, high point, and identity fields are excluded.
- Use a single 80/20 expedition-group split with seed 42 and fit age imputation and model preprocessing on the training fold. The split measures generalization to held-out expeditions in the same dataset. The same peak or a returning climber can occur across folds.
- The runtime uses `models/summit_forest.npz`, copied from the team’s original NumPy export (SHA-256 `d500139ce9adae01539f2110b1d3efa7863fb9b8e30291cbd9c55e4af027b5d1`). The original training notebook imputed age before splitting, which can leak test-fold information. The new notebook fits imputation on training rows. The refitted forest scores 0.765 accuracy, 0.489 F1, and 0.808 ROC-AUC. Reference profile checks verify the bundled export separately.

## Applicability

The runtime covers 5,407–8,850 m and ages 15–80, using the four named seasons, M/F as recorded in the source, and the public role choices in `summit.ROLES`. The records are predominantly male and include relatively few older climbers. The model has no Tian Shan, beginner-only, or individual-risk validation. Recorded oxygen use may be associated with route, support and expedition decisions, so changing this input in the explanation shows a model comparison without estimating a causal effect. No calibration assessment was performed.

## Reproduce locally

Inference and the standard-library tests require Python 3.10+ and NumPy. The notebook also requires pandas, scikit-learn and a Python Jupyter kernel (`ipykernel`). For headless execution install `nbclient`.

From the repository root, set `TRAIL_RAW_DATA` to the directory containing both CSVs or place authorized local copies under `data/`. Run `python -m unittest -v` and execute all cells in [06_ml_summit.ipynb](06_ml_summit.ipynb).
