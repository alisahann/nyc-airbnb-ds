# NYC Airbnb – End-to-End Data Science Project

Design Project course work. An end-to-end data science project on New York City Airbnb listings, following the structure of the course *Python A-Z: Veri Bilimi ve Machine Learning* (M. Vahit Keskin): data literacy → Pandas → EDA → statistics → preprocessing → machine learning (regression, classification, unsupervised).

## Business question
How accurately can we estimate the historical (early-2021) nightly price of a New York City Airbnb listing from characteristics known **before guests stay**, and which characteristics drive it?
Secondary question: which listing and host characteristics are associated with Superhost status?

## Targets and metrics
- **Regression:** `price` (USD), modeled as `log(1 + price)`. Primary metric: cross-validated RMSE on the log scale; MAE and median absolute error in USD for interpretation; median baseline (`DummyRegressor`).
- **Classification:** `host_is_superhost`. Primary metric: ROC-AUC; PR-AUC, recall and F1 for the Superhost class.
- Review scores are created after a stay, so they are excluded from the primary price model.

## Data
- **Source:** Kaggle – [Airbnb Listings & Reviews](https://www.kaggle.com/datasets/mysarahmadbhat/airbnb-listings-reviews) (mysarahmadbhat), originally from Inside Airbnb via Maven Analytics.
- **License:** CC0 Public Domain.
- **Scope:** New York City subset – 37,012 listings × 33 columns. Snapshot is historical (last review 2021-02-05, COVID period).

Raw data is **not** committed. To reproduce:
1. Download the dataset zip from the Kaggle link above.
2. Extract `Listings.csv`, `Reviews.csv` and the two data dictionaries into `data/raw/`.

## Project structure
```
data/raw/            raw Kaggle files (not in git)
data/processed/      cleaned data produced by notebooks (not in git)
data/splits/         frozen train/test assignment + per-task CV folds (listing_id -> fold) + manifests (in git)
notebooks/           one notebook per stage, run in order
src/                 reusable Python functions
configs/             settings (random_state, paths)
tests/               light checks for src/ functions
reports/figures/     saved figures
reports/tables/      saved comparison tables
reports/*.pptx       interim presentation (S0-S10)
artifacts/           saved models and pipelines (not in git)
```

## Notebooks
Run the notebooks in order (later notebooks read files written by earlier ones).

| # | Notebook | Stage | Status |
|---|---|---|---|
| 01 | `01_first_look.ipynb` | Data check + first look (S1/S4) | done |
| 02 | `02_problem_definition.ipynb` | Problem definition, variable dictionary, target & metrics (S2) | done |
| 03 | `03_python_toolkit.ipynb` | Python toolkit (`src/`), tests, data-quality report, clean-clone check (S3) | done |
| 04 | `04_pandas_manipulation.ipynb` | NumPy & Pandas: selection, groupby, pivot tables, joins; writes `data/processed/ny_listings_enriched.pkl` (S4) | done |
| 05 | `05_eda.ipynb` | Exploratory data analysis: 17 figures in `reports/figures/`, a dataset story per block, stratified views with CIs (S5) | done |
| 06 | `06_statistics.ipynb` | Statistics: sampling, CIs, distributions, hypothesis tests with effect sizes and Holm correction, adjusted OLS (S6) | done |
| 07 | `07_split_preprocessing.ipynb` | Host-grouped train/test split (no host in both), training-only preprocessing audit (outliers, IQR/LOF, missing data, encoding, scaling), preprocessing pipeline and imputation masking experiment (S7) | done |
| 08 | `08_ml_setup.ipynb` | ML setup: persisted host-grouped 5-fold CV per task, metrics and Dummy baselines, random vs grouped CV (optimism), imputation compared by CV, leakage checklist (S8) | done |
| 09 | `09_linear_models.ipynb` | Linear models (ML II): OLS, PCR, PLS, Ridge, Lasso, ElasticNet on the shared host-grouped folds; capacity spline features (FE1), ablations, winsorization sensitivity, one-SE style selection; Ridge + FE1 is the linear reference for S10 (S9) | done |
| 10 | `10_nonlinear_models.ipynb` | Nonlinear regression (ML III): KNN, SVR, ANN, CART, Bagging, RF, GBM, XGBoost, LightGBM, CatBoost on the same folds, comparison with Ridge + FE1 (S10) | done |
| 11 | `11_classification.ipynb` | Classification (ML IV): Superhost status, all course classifiers compared on ROC-AUC, cross-fitted thresholds (S11) | done |
| 12 | `12_unsupervised.ipynb` | Unsupervised learning (ML V): PCA, K-Means, hierarchical clustering; exploratory only (S12) | done |
| 13 | `13_sqlite.ipynb` | Databases: builds `data/processed/nyc_airbnb.sqlite` (6 tables), S4 aggregations in SQL, 12 SQL-vs-pandas equality checks (S13) | done |
| 14 | `14_final_model.ipynb` | Final model selection: speed protocol, freeze file (`reports/tables/14_freeze.json`), dress rehearsal, then one scoring run on the locked test set (S14) | test scored once (2026-12-23), final report in progress |

## Environment
```bash
conda env create -f environment.yml
conda activate dsproj
jupyter lab
```
Python 3.11, pandas 3.0, scikit-learn 1.9. Random seed: `42`.

Run the tests (from the project root, no raw data needed):
```bash
python -m tests.test_src
```

## Method notes
- The train/test split is made at the start of preprocessing and grouped by host (`StratifiedGroupKFold` by `host_id`, stratified on `room_type`), so no host appears in both parts; the test set is used **once**, at the end. Later notebooks load it with `src.split_utils.train_test(df)`.
- All learned preprocessing steps are fitted inside scikit-learn Pipelines to avoid data leakage.
- Model evaluation uses 5-fold cross-validation on the training part, grouped by host and stratified per task (`data/splits/cv_folds_price.csv`, `cv_folds_superhost.csv`; load with `src.cv_utils.load_folds`). Every model of a task uses the same folds, so comparisons are paired. A random K-fold would put 35% of validation listings next to a sibling listing of the same host in the fitting part and overstate performance (notebook 08, Part B).
