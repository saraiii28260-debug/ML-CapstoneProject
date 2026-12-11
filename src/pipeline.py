"""End-to-end pipeline for the California Housing capstone project.

Runs: cleaning -> EDA figures -> regression -> classification -> clustering.
Writes figures to results/figures/ and metrics to results/metrics.json.
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error,
                             precision_score, recall_score, r2_score,
                             roc_auc_score, roc_curve, silhouette_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
TEST_SIZE = 0.2
CLASS_THRESHOLD = 200_000
CLUSTER_K = 5
CLUSTER_FEATURES = ["median_income", "latitude", "longitude"]
CATEGORICAL = ["ocean_proximity"]

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "results" / "figures"
RES_DIR = ROOT / "results"

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 120, "font.size": 10,
                     "axes.titlesize": 11, "figure.autolayout": True})


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / name, bbox_inches="tight")
    plt.close(fig)


def load_raw() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "housing_raw.csv")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["total_bedrooms"] = df["total_bedrooms"].fillna(df["total_bedrooms"].median())
    df["rooms_per_household"] = df["total_rooms"] / df["households"]
    df["bedrooms_per_room"] = df["total_bedrooms"] / df["total_rooms"]
    df["population_per_household"] = df["population"] / df["households"]
    return df


def encode(df: pd.DataFrame) -> pd.DataFrame:
    return pd.get_dummies(df, columns=CATEGORICAL, drop_first=True, dtype=int)


def build_clean_dataset() -> pd.DataFrame:
    raw = load_raw()
    out = encode(clean(raw))
    out.to_csv(DATA_DIR / "housing_clean.csv", index=False)
    return out


def eda_figures(df: pd.DataFrame) -> dict:
    facts = {}
    facts["n_rows"], facts["n_cols"] = int(df.shape[0]), int(df.shape[1])
    facts["missing_before"] = {k: int(v) for k, v in df.isna().sum().items() if v}

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(df["median_house_value"] / 1000, bins=50, ax=ax, color="#3b6ea5")
    ax.set(xlabel="Median house value (thousand USD)", ylabel="Block groups",
           title="Distribution of the target: median house value")
    save(fig, "01_target_distribution.png")

    num = df.select_dtypes(include=[np.number])
    fig, ax = plt.subplots(figsize=(8.4, 6.6))
    sns.heatmap(num.corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                annot_kws={"size": 7}, cbar_kws={"shrink": .8}, ax=ax)
    ax.set_title("Correlation matrix of numeric features")
    save(fig, "02_correlation_heatmap.png")
    corr = num.corr()["median_house_value"].drop("median_house_value").sort_values()
    facts["corr_with_target"] = {k: round(float(v), 3) for k, v in corr.items()}

    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(df["longitude"], df["latitude"], c=df["median_house_value"] / 1000,
                    s=6, cmap="viridis", alpha=.75)
    plt.colorbar(sc, ax=ax, label="Median house value (thousand USD)")
    ax.set(xlabel="Longitude", ylabel="Latitude",
           title="Geographic distribution of house values in California")
    save(fig, "03_geography_scatter.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.scatterplot(data=df, x="median_income", y=df["median_house_value"] / 1000,
                    hue="ocean_proximity", s=8, alpha=.6, ax=ax, legend="brief")
    ax.set(xlabel="Median income (10k USD)", ylabel="Median house value (thousand USD)",
           title="House value vs. income, by ocean proximity")
    save(fig, "04_income_vs_value.png")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, col in zip(axes, ["median_house_value", "median_income", "housing_median_age"]):
        sns.boxplot(y=df[col], ax=ax, color="#88a9c3")
        ax.set(title=col.replace("_", " "), ylabel="")
    fig.suptitle("Box plots: outliers in the main numeric variables", y=1.02)
    save(fig, "05_boxplots.png")

    facts["ocean_proximity_counts"] = {k: int(v) for k, v in df["ocean_proximity"].value_counts().items()}
    facts["value_capped_rows"] = int((df["median_house_value"] >= 500_000).sum())
    facts["target_mean"] = round(float(df["median_house_value"].mean()), 1)
    facts["target_median"] = round(float(df["median_house_value"].median()), 1)
    facts["target_std"] = round(float(df["median_house_value"].std()), 1)
    facts["target_min"] = float(df["median_house_value"].min())
    facts["target_max"] = float(df["median_house_value"].max())
    return facts


def regression(d: pd.DataFrame, facts: dict) -> dict:
    y = d["median_house_value"]
    X = d.drop(columns=["median_house_value"])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    scaler = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)

    def scores(model, Xa, ya):
        p = model.predict(Xa)
        return {"mse": float(mean_squared_error(ya, p)),
                "rmse": float(np.sqrt(mean_squared_error(ya, p))),
                "mae": float(mean_absolute_error(ya, p)),
                "r2": float(r2_score(ya, p))}

    lin = LinearRegression().fit(Xtr_s, ytr)
    pte = lin.predict(Xte_s)
    res = {"linear": scores(lin, Xte_s, yte)}
    res["linear"]["train"] = scores(lin, Xtr_s, ytr)
    res["baseline_mean"] = {
        "rmse": float(np.sqrt(mean_squared_error(yte, np.full(len(yte), float(ytr.mean()))))),
        "r2": 0.0}

    comparisons = {}
    for name, model in [("ridge_alpha1", Ridge(alpha=1.0)),
                        ("gradient_boosting", GradientBoostingRegressor(random_state=RANDOM_STATE))]:
        m = model.fit(Xtr_s, ytr)
        p = m.predict(Xte_s)
        comparisons[name] = {"rmse": float(np.sqrt(mean_squared_error(yte, p))),
                             "r2": float(r2_score(yte, p)),
                             "mae": float(mean_absolute_error(yte, p))}
    res["comparisons"] = comparisons

    coefs = pd.Series(lin.coef_, index=X.columns).sort_values()
    res["coefficients"] = {k: round(float(v), 1) for k, v in coefs.items()}

    fig, ax = plt.subplots(figsize=(5.6, 5))
    ax.scatter(yte / 1000, pte / 1000, s=6, alpha=.35, color="#3b6ea5")
    lim = [0, 520]
    ax.plot(lim, lim, "r--", lw=1.2, label="Perfect prediction")
    ax.set(xlabel="Actual value (thousand USD)", ylabel="Predicted value (thousand USD)",
           title=f"Linear regression: predicted vs. actual (R2 = {res['linear']['r2']:.3f})", xlim=lim, ylim=lim)
    ax.legend()
    save(fig, "06_predicted_vs_actual.png")

    resid = yte - pte
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(resid / 1000, bins=60, ax=ax, color="#c1666b")
    ax.axvline(0, color="k", lw=1, ls="--")
    ax.set(xlabel="Residual (thousand USD)", ylabel="Block groups",
           title="Distribution of regression residuals on the test set")
    save(fig, "07_residuals.png")

    fig, ax = plt.subplots(figsize=(7, 4.6))
    coefs.plot(kind="barh", ax=ax, color="#4f7cac")
    ax.set(xlabel="Coefficient (USD per 1 standard deviation)",
           title="Standardised linear regression coefficients")
    save(fig, "08_regression_coefficients.png")
    return res


def classification(d: pd.DataFrame, facts: dict) -> dict:
    d = d.copy()
    d["high_value"] = (d["median_house_value"] > CLASS_THRESHOLD).astype(int)
    y = d["high_value"]
    X = d.drop(columns=["median_house_value", "high_value"])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=TEST_SIZE,
                                          random_state=RANDOM_STATE, stratify=y)
    scaler = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)

    out = {"threshold": CLASS_THRESHOLD, "positive_share": float(y.mean()),
           "n_train": int(len(ytr)), "n_test": int(len(yte))}

    logit = LogisticRegression(max_iter=2000).fit(Xtr_s, ytr)
    proba = logit.predict_proba(Xte_s)[:, 1]
    pred = (proba >= 0.5).astype(int)
    cm = confusion_matrix(yte, pred)
    out["logistic"] = {"accuracy": float(accuracy_score(yte, pred)),
                       "precision": float(precision_score(yte, pred)),
                       "recall": float(recall_score(yte, pred)),
                       "f1": float(f1_score(yte, pred)),
                       "roc_auc": float(roc_auc_score(yte, proba)),
                       "confusion_matrix": cm.tolist()}
    out["logistic"]["train_accuracy"] = float(accuracy_score(ytr, logit.predict(Xtr_s)))

    tree = DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE).fit(Xtr, ytr)
    tpred = tree.predict(Xte)
    out["decision_tree"] = {"accuracy": float(accuracy_score(yte, tpred)),
                            "precision": float(precision_score(yte, tpred)),
                            "recall": float(recall_score(yte, tpred)),
                            "f1": float(f1_score(yte, tpred)),
                            "roc_auc": float(roc_auc_score(yte, tree.predict_proba(Xte)[:, 1])),
                            "max_depth": 6}

    coefs = pd.Series(logit.coef_[0], index=X.columns).sort_values()
    out["coefficients"] = {k: round(float(v), 3) for k, v in coefs.items()}

    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["Predicted <=200k", "Predicted >200k"],
                yticklabels=["Actual <=200k", "Actual >200k"])
    ax.set_title("Logistic regression: confusion matrix (test set)")
    save(fig, "09_confusion_matrix.png")

    fpr, tpr, _ = roc_curve(yte, proba)
    fig, ax = plt.subplots(figsize=(5, 4.4))
    ax.plot(fpr, tpr, lw=2, label=f"Logistic regression (AUC = {out['logistic']['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random guess")
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title="ROC curve, high-value classifier", xlim=[0, 1], ylim=[0, 1.01])
    ax.legend(loc="lower right")
    save(fig, "10_roc_curve.png")
    return out


def clustering(d: pd.DataFrame, facts: dict) -> dict:
    X = d[CLUSTER_FEATURES]
    Xs = StandardScaler().fit_transform(X)
    ks = list(range(2, 11))
    inertia, sil = [], []
    rng = np.random.RandomState(0)
    idx = rng.choice(len(Xs), size=min(5000, len(Xs)), replace=False)
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Xs)
        inertia.append(float(km.inertia_))
        sil.append(float(silhouette_score(Xs[idx], km.labels_[idx])))

    km = KMeans(n_clusters=CLUSTER_K, n_init=10, random_state=RANDOM_STATE).fit(Xs)
    labels = km.labels_
    out = {"features": CLUSTER_FEATURES, "k": CLUSTER_K,
           "inertia": dict(zip([str(k) for k in ks], [round(v, 1) for v in inertia])),
           "silhouette": dict(zip([str(k) for k in ks], [round(v, 4) for v in sil])),
           "silhouette_final": float(silhouette_score(Xs[idx], labels[idx])),
           "best_silhouette_k": int(ks[int(np.argmax(sil))]),
           "best_silhouette": float(max(sil))}

    prof = d.assign(cluster=labels).groupby("cluster").agg(
        block_groups=("median_house_value", "size"),
        median_income=("median_income", "mean"),
        house_value=("median_house_value", "mean"),
        house_age=("housing_median_age", "mean"),
        rooms_per_household=("rooms_per_household", "mean"),
        latitude=("latitude", "mean"),
        longitude=("longitude", "mean"),
    ).round(2).sort_values("median_income")
    prof.to_csv(RES_DIR / "cluster_profiles.csv")
    out["profiles"] = prof.reset_index().to_dict(orient="records")
    d.assign(cluster=labels).to_csv(DATA_DIR / "housing_clustered.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(ks, inertia, "o-", color="#3b6ea5")
    axes[0].axvline(CLUSTER_K, color="r", ls="--", lw=1)
    axes[0].set(xlabel="Number of clusters K", ylabel="Inertia (within-cluster SSE)",
                title="Elbow method")
    axes[1].plot(ks, sil, "o-", color="#c1666b")
    axes[1].axvline(CLUSTER_K, color="r", ls="--", lw=1)
    axes[1].set(xlabel="Number of clusters K", ylabel="Silhouette score",
                title="Silhouette score vs. K")
    save(fig, "11_elbow_silhouette.png")

    fig, ax = plt.subplots(figsize=(8, 6))
    pal = sns.color_palette("tab10", CLUSTER_K)
    for c in range(CLUSTER_K):
        m = labels == c
        ax.scatter(d.loc[m, "longitude"], d.loc[m, "latitude"], s=6, alpha=.6,
                   color=pal[c], label=f"Cluster {c}")
    ax.set(xlabel="Longitude", ylabel="Latitude", title="K-means clusters on the California map")
    ax.legend(markerscale=3, loc="upper right", fontsize=8)
    save(fig, "12_cluster_map.png")

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    for c in range(CLUSTER_K):
        m = labels == c
        ax.scatter(d.loc[m, "median_income"], d.loc[m, "median_house_value"] / 1000,
                   s=6, alpha=.5, color=pal[c], label=f"Cluster {c}")
    ax.set(xlabel="Median income (10k USD)", ylabel="Median house value (thousand USD)",
           title="Clusters in income vs. house value space")
    ax.legend(fontsize=8)
    save(fig, "13_cluster_income_value.png")
    return out


def main():
    RES_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_raw()
    facts = eda_figures(clean(raw))
    d = build_clean_dataset()
    metrics = {"dataset": facts}
    metrics["regression"] = regression(d, facts)
    metrics["classification"] = classification(d, facts)
    metrics["clustering"] = clustering(d, facts)
    metrics["config"] = {"random_state": RANDOM_STATE, "test_size": TEST_SIZE,
                         "n_features_encoded": int(d.shape[1] - 1)}
    (RES_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("regression:", json.dumps(metrics["regression"]["linear"]))
    print("comparisons:", json.dumps(metrics["regression"]["comparisons"]))
    print("classification:", json.dumps({k: v for k, v in metrics["classification"]["logistic"].items()}))
    print("tree:", json.dumps(metrics["classification"]["decision_tree"]))
    print("clustering:", metrics["clustering"]["k"], metrics["clustering"]["silhouette_final"], metrics["clustering"]["best_silhouette_k"])
    print("profiles:")
    print(pd.DataFrame(metrics["clustering"]["profiles"]).to_string())


if __name__ == "__main__":
    main()
