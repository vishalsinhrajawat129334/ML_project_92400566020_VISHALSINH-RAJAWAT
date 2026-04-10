# 🚕 NYC Taxi Trip Duration — ML Pipeline

A complete end-to-end machine learning regression pipeline on the **NYC Taxi Trip Duration** dataset (Kaggle). Covers every stage from raw data loading through feature engineering, outlier removal, feature selection, and multi-model comparison.

---

## 📁 Project Structure

```
.
├── pipeline.py                  # Main ML pipeline script
├── train.csv                    # Raw dataset (1,458,644 rows)
├── README.md                    # This file
└── outputs/
    ├── eda_plots.png            # Trip duration, passenger count, pickup map
    ├── outlier_boxplots.png     # Boxplots before outlier removal
    ├── correlation_matrix.png   # Feature correlation heatmap
    ├── model_comparison.png     # Model performance bar charts
    └── stats.json               # All pipeline stats (machine-readable)
```

---

## 📦 Requirements

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

> **Google Colab:** All libraries are pre-installed. Upload `train.csv` and set `DATA_PATH`.

---

## 🗂️ Dataset

| Field | Detail |
|---|---|
| **Source** | [Kaggle — NYC Taxi Trip Duration](https://www.kaggle.com/competitions/nyc-taxi-trip-duration) |
| **File** | `train.csv` |
| **Rows** | 1,458,644 |
| **Columns** | 11 (id, vendor_id, pickup_datetime, dropoff_datetime, passenger_count, pickup_longitude, pickup_latitude, dropoff_longitude, dropoff_latitude, store_and_fwd_flag, trip_duration) |
| **Target** | `trip_duration` (seconds) |

---

## 🔄 Pipeline Steps

| Step | Function | Description |
|---|---|---|
| 1 | `load_data()` | Load CSV, inspect shape, dtypes, head |
| 2 | `perform_eda()` | Distribution & scatter plots |
| 3 | `handle_missing()` | Drop rows with null values |
| 4 | `encode_categoricals()` | Label-encode `store_and_fwd_flag`; extract `hour`, `day_of_week`, `month` from datetime |
| 5 | `engineer_features()` | Compute Haversine distance (km) between pickup & dropoff |
| 6 | `outlier_analysis()` | Boxplots + filter extreme values |
| 7 | `plot_correlation_matrix()` | Seaborn heatmap of all features |
| 8 | `scale_features()` | StandardScaler normalization |
| 9 | `select_features()` | SelectKBest (f_regression, k=10) |
| 10 | `greedy_feature_selection()` | Forward selection with Ridge + 3-fold CV |
| 11 | `evaluate_models()` | Train & compare 7 regressors |
| 12 | `print_summary()` | Final performance report |

---

## 🧠 Feature Engineering

- **Haversine Distance** — Great-circle distance (km) between pickup and dropoff coordinates using the Haversine formula.
- **Datetime Decomposition** — `pickup_datetime` parsed into `hour`, `day_of_week`, `month`.
- **Label Encoding** — `store_and_fwd_flag` (`N` → 0, `Y` → 1).

---

## 🚫 Outlier Removal

| Column | Filter Applied |
|---|---|
| `trip_duration` | 60 s < duration < 10,800 s (3 hrs) |
| `distance_km` | 0.1 km < distance < 100 km |
| `passenger_count` | 1 ≤ passengers ≤ 6 |

- Rows removed: **8,394**
- Rows remaining: **1,440,250**

---

## 📊 Feature Selection (SelectKBest, k=10)

Selected features ranked by F-score:

| Rank | Feature |
|---|---|
| 1 | distance_km |
| 2 | dropoff_longitude |
| 3 | dropoff_latitude |
| 4 | pickup_longitude |
| 5 | pickup_latitude |
| 6 | hour |
| 7 | day_of_week |
| 8 | vendor_id |
| 9 | month |
| 10 | store_and_fwd_flag |

---

## 🤖 Model Results

Trained on 80% split (115,220 sample), evaluated on 20% hold-out:

| Rank | Model | R² | RMSE (s) | MAE (s) |
|---|---|---|---|---|
| 🥇 | **Random Forest** | **0.7543** | **321.05** | **204.24** |
| 🥈 | Decision Tree | 0.7343 | 338.29 | 218.85 |
| 🥉 | Gradient Boosting | 0.6994 | 355.11 | 231.05 |
| 4 | K-Nearest Neighbors | 0.6899 | 360.68 | 236.86 |
| 5 | Linear Regression | 0.6027 | 413.72 | 280.58 |
| 6 | Ridge Regression | 0.6027 | 413.72 | 280.58 |
| 7 | Lasso Regression | 0.6027 | 413.72 | 280.60 |

### 🏆 Best Model: Random Forest
- **R²:** 0.7543
- **RMSE:** 321.05 seconds (~5.35 minutes)
- **MAE:** 204.24 seconds (~3.4 minutes)

---

## 📈 Output Plots

| File | Description |
|---|---|
| `eda_plots.png` | Trip duration histogram, passenger count distribution, NYC pickup scatter map |
| `outlier_boxplots.png` | Boxplots for trip_duration, distance_km, passenger_count |
| `correlation_matrix.png` | Pearson correlation heatmap across all features |
| `model_comparison.png` | Horizontal bar charts: R², RMSE, MAE across all 7 models |

---

## ▶️ How to Run

```bash
# 1. Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn

# 2. Set the dataset path in pipeline.py
DATA_PATH = "train.csv"

# 3. Run
python pipeline.py
```

---

## 📝 Notes

- Greedy forward feature selection uses **Ridge regression** with **3-fold cross-validation**
- Large dataset (1.4M rows) — sampled to 10% for tree-based and KNN models to keep runtime practical; linear models use full data
- All plots are saved as high-resolution PNG (150 DPI)
