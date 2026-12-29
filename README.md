# DiabetesHealth · FEE308 Data Mining final project

Can a short health survey separate people who report prediabetes or diabetes from people who report neither?

## Files
| Member | Feature selection | Notebook | Script | Result table |
|---|---|---|---|---|
| Ahmet Demir | L1 (Lasso), 12 features | `AhmetDemir_23040102028_DiabetesHealth_FEE308_1.ipynb` | `AhmetDemir_23040102028_DiabetesHealth_FEE308_1.py` | `comparison_table.csv` |
| Mehmet Ali Yılmaz | Mutual information, 18 features | `MehmetAliYilmaz_24040102008_DiabetesHealth_FEE308_1.ipynb` | `MehmetAliYilmaz_24040102008_DiabetesHealth_FEE308_1.py` | `comparison_table_MI.csv` |

`requirements.txt` lists the package versions. `data.csv` is the dataset.

## Data
CDC Diabetes Health Indicators, UCI Machine Learning Repository, dataset 891, doi: 10.24432/C53919. Licence: CC0: Public Domain, as listed on the linked Kaggle release by A. Teboul (https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset).
If `data.csv` is missing, download it from https://archive.ics.uci.edu/static/public/891/data.csv and place it next to the notebooks. Expected shape: 253,680 rows, 23 columns.

## Run order
1. Install Python 3.13.
2. Run `pip install -r requirements.txt`.
3. Open each notebook and choose **Run All**, or run the script with the same name. The order of the two members does not matter. Each takes about 35 minutes on a computer with 2 processor cores.

All random steps use `SEED = 42`. The saved outputs of each notebook come from one complete run from top to bottom, in one environment.

## Shared protocol
Both notebooks use the same data, split, preparation step, folds, metrics, models and decision threshold (0.5). Only the feature-selection step differs, so the rows for all 23 features are identical in both tables. The test set is used only at the end and not for any choice. An earlier draft of the project had used another split of the same data; see the limitations section.
