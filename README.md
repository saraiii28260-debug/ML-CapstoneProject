# ML Capstone Project — California Housing

An end-to-end machine learning project on the **California Housing** dataset: exploratory analysis and
preprocessing, then three modelling tasks on the same cleaned data — **linear regression**, **logistic
regression (binary classification)** and **K-Means clustering** — with full evaluation and a written report.

**Full report:** [`project_report.pdf`](project_report.pdf)
**Plain-language walkthrough:** [`EXPLAINER.md`](EXPLAINER.md) — what each step does, why, and the numbers to quote.
**Google Colab notebook:** [Open in Google Colab](https://colab.research.google.com/drive/1uqnRtmrjlwBZE3Ooz5682VGsRoIjJfiN) (see *Running on Google Colab* below)

---

## Results at a glance

| Task | Model | Main metrics |
|---|---|---|
| Regression — predict median house value | Linear Regression | RMSE **$72,669**, MAE $50,889, R² **0.597** |
| Classification — expensive vs affordable (> $200k) | Logistic Regression | Accuracy **83.6%**, Precision 0.815, Recall 0.790, AUC **0.914** |
| Clustering — housing market segments | K-Means, K = 5 | Silhouette **0.390** on income + latitude + longitude |

For reference: predicting the training mean for every row gives RMSE $114,486, and gradient boosting on the
same features reaches R² 0.781 (RMSE $53,616) — see the regression notebook.

---

## Repository structure

```
ML-CapstoneProject/
├── data/
│   ├── housing_raw.csv        # exactly as downloaded, never edited
│   ├── housing_clean.csv      # cleaned + encoded + feature-engineered
│   └── housing_clustered.csv  # clean data with the K-Means cluster label
├── notebooks/
│   ├── 01_eda_preprocessing.ipynb   # loading, cleaning, encoding, EDA, scaling, split
│   ├── 02_regression.ipynb          # Linear Regression + metrics and plots
│   ├── 03_classification.ipynb      # Logistic Regression + confusion matrix, ROC
│   └── 04_clustering.ipynb          # K-Means, elbow method, silhouette, cluster profiles
├── results/
│   ├── figures/               # all plots used in the report (13 PNGs)
│   ├── metrics_*.json         # every metric, machine-readable
│   ├── cluster_profiles.csv
│   ├── regression_comparison.csv
│   └── classification_comparison.csv
├── scripts/
│   ├── build_report.py        # regenerates project_report.pdf from the results
│   └── fetch_data.py          # downloads the raw CSV if it is missing
├── src/
│   └── pipeline.py            # one script that reruns the whole project end to end
├── EXPLAINER.md
├── requirements.txt
├── README.md
└── project_report.pdf
```

---

## Data

**California Housing** — 20,640 census block groups from the 1990 California census, originally distributed
through the StatLib repository (Pace & Barry, 1997) and published on Kaggle as *California Housing Prices*.

| Column | Meaning |
|---|---|
| `longitude`, `latitude` | Block group centre |
| `housing_median_age` | Median age of the houses |
| `total_rooms`, `total_bedrooms` | Totals per block group |
| `population`, `households` | People and households per block group |
| `median_income` | Median household income (in tens of thousands of USD) |
| `ocean_proximity` | Categorical: `<1H OCEAN`, `INLAND`, `NEAR OCEAN`, `NEAR BAY`, `ISLAND` |
| `median_house_value` | **Target** — median house value in USD |

The target is capped at $500,001 in the source data (992 rows), which puts a ceiling on how well any model
can do at the top of the range. This is documented rather than hidden.

---

## How to run

### Option 1 — locally

```bash
git clone <your-repo-url>
cd ML-CapstoneProject

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Then either open the notebooks:

```bash
jupyter notebook notebooks/
```

and run them in order (01 → 04), or run the whole pipeline as a script:

```bash
python src/pipeline.py
```

`src/pipeline.py` reruns every step, rewrites `data/housing_clean.csv`, all figures in `results/figures/`
and `results/metrics.json` in about 15 seconds.

To rebuild the report PDF after changing results:

```bash
python scripts/build_report.py     # needs Google Chrome installed
```

### Option 2 — Google Colab (no local install)

1. Go to [colab.research.google.com](https://colab.research.google.com) → **File → Upload notebook** and
   choose `notebooks/01_eda_preprocessing.ipynb`.
2. In the first cell, fetch the project data:

   ```python
   !pip -q install pandas numpy scikit-learn matplotlib seaborn
   !git clone <your-repo-url> ML-CapstoneProject
   %cd ML-CapstoneProject
   ```

   or, without a repo, upload `housing_raw.csv` with the folder icon on the left and run
   `!mkdir -p data && mv housing_raw.csv data/`.
3. Run all cells. Notebooks 02–04 need `data/housing_clean.csv`, which notebook 01 creates — so run 01 first
   (or upload `data/housing_clean.csv` too).
4. **Share settings:** click *Share* (top right) → *Anyone with the link* → *Viewer*, then copy the link and
   paste it into `project_report.pdf` and into the line at the top of this README.

The notebooks find the project root automatically, so they run correctly whether the working directory is the
repo root or `notebooks/`.

---

## Method summary

1. **Cleaning.** 207 missing `total_bedrooms` values imputed with the column median (the column is
   right-skewed, so the median is not dragged by outliers). No duplicate rows.
2. **Encoding.** `ocean_proximity` one-hot encoded (nominal, no order), one category dropped as the reference
   level.
3. **Feature engineering.** Three ratios: `rooms_per_household`, `bedrooms_per_room`,
   `population_per_household` — raw counts mostly measure block-group size.
4. **EDA.** Target distribution and the $500k cap, correlation matrix (`median_income` r = 0.69), the
   geographic map of prices, income vs. value, box plots for outliers.
5. **Scaling and split.** `StandardScaler` fitted on the training rows only, 80/20 split with
   `random_state=42`, identical in every notebook.
6. **Regression.** Linear Regression on standardised features; MSE, RMSE, MAE, R²; residuals and coefficients;
   compared with a mean baseline, Ridge, a decision tree and gradient boosting.
7. **Classification.** Label `high_value = median_house_value > $200,000` (42% positive); target dropped from
   the features to avoid leakage; accuracy, confusion matrix, precision/recall/F1, ROC-AUC, threshold sweep;
   compared with a depth-6 decision tree.
8. **Clustering.** K-Means on `median_income`, `latitude`, `longitude`; elbow method and silhouette to choose
   K; K = 5; silhouette score; cluster profiles and map.

---

## Reproducibility

* All randomness is seeded (`random_state=42`), so every number in the report is reproducible by rerunning.
* The raw CSV is committed untouched; every derived file is generated by code.
* Metrics are saved to `results/metrics_*.json` so they can be checked without reading the notebooks.
* Environment: Python 3.10, scikit-learn 1.7.2, pandas 2.3.3, numpy 2.2.6, matplotlib 3.10.9, seaborn 0.13.2.

---

## References

* Pace, R. K. and Barry, R. (1997). Sparse Spatial Autoregressions. *Statistics & Probability Letters*, 33(3), 291–297.
* Géron, A. (2022). *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (3rd ed.). O'Reilly.
* scikit-learn developers. *User Guide*. https://scikit-learn.org/stable/user_guide.html
* Kaggle. *California Housing Prices*. https://www.kaggle.com/datasets/camnugent/california-housing-prices

---

## Notes

This project was built as a course capstone. The goal was a thoughtful, reproducible pipeline and an honest
reading of the results — including the parts that did not work well (the $500k cap, the linear model's
under-prediction of expensive areas, the elbow and silhouette disagreeing on K) — rather than the most
complex model possible.
