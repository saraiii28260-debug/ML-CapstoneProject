"""Generate project_report.pdf from the saved metrics and figures.

Reads results/metrics_*.json and results/figures/*.png, writes report.html, then uses
Google Chrome in headless mode to print it to project_report.pdf.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"

reg = json.loads((RES / "metrics_regression.json").read_text())
cls = json.loads((RES / "metrics_classification.json").read_text())
clu = json.loads((RES / "metrics_clustering.json").read_text())
overall = json.loads((RES / "metrics.json").read_text())

lin = reg["linear"]
lr = cls["logistic"]
dt = cls["decision_tree"]
tn, fp = lr["confusion_matrix"][0]
fn, tp = lr["confusion_matrix"][1]
n_test = tn + fp + fn + tp
acc = lr["accuracy"]
base_acc = 1 - cls["positive_share"]

comp_reg = {r["model"]: r for r in reg["comparison"]}
gb = comp_reg["Gradient Boosting"]
ridge = comp_reg["Ridge (alpha=1)"]

# Residual diagnostics for the linear model (same split and seed as notebook 02).
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

_df = pd.read_csv(ROOT / "data" / "housing_clean.csv")
_X = _df.drop(columns=["median_house_value"])
_y = _df["median_house_value"]
_Xtr, _Xte, _ytr, _yte = train_test_split(_X, _y, test_size=0.2, random_state=42)
_sc = StandardScaler().fit(_Xtr)
_resid = _yte - LinearRegression().fit(_sc.transform(_Xtr), _ytr).predict(_sc.transform(_Xte))
MEAN_RESID = float(_resid.mean())
STD_RESID = float(_resid.std())

profiles = clu["profiles"]
sil = clu["silhouette"]

def money(v):
    return f"${v:,.0f}"

def fig(name, caption, width="100%"):
    return (f'<figure><img src="results/figures/{name}" style="width:{width}">'
            f'<figcaption>{caption}</figcaption></figure>')

COLAB_URL = "https://colab.research.google.com/drive/1uqnRtmrjlwBZE3Ooz5682VGsRoIjJfiN"
COLAB = f'<a href="{COLAB_URL}">{COLAB_URL}</a>'

CSS = """
@page { size: A4; margin: 18mm 16mm 18mm 16mm; }
* { box-sizing: border-box; }
body { font-family: "DejaVu Serif", Georgia, serif; font-size: 10.2pt; line-height: 1.5;
       color: #1c1c1c; margin: 0; }
h1, h2, h3, h4 { font-family: "DejaVu Sans", Helvetica, Arial, sans-serif; color: #12354f; }
h1 { font-size: 20pt; margin: 0 0 4pt 0; }
h2 { font-size: 13.5pt; margin: 20pt 0 6pt 0; padding-bottom: 3pt;
     border-bottom: 1.5pt solid #12354f; page-break-after: avoid; }
h3 { font-size: 11.4pt; margin: 14pt 0 4pt 0; page-break-after: avoid; }
h4 { font-size: 10.4pt; margin: 10pt 0 3pt 0; color: #2f5d7c; page-break-after: avoid; }
p { margin: 0 0 6pt 0; text-align: justify; }
ul, ol { margin: 0 0 7pt 0; padding-left: 16pt; }
li { margin-bottom: 2.5pt; }
table { width: 100%; border-collapse: collapse; margin: 7pt 0 10pt 0; font-size: 9.1pt;
        font-family: "DejaVu Sans", Helvetica, Arial, sans-serif; page-break-inside: avoid; }
th { background: #12354f; color: #fff; text-align: left; padding: 4pt 6pt; font-weight: 600; }
td { padding: 3.4pt 6pt; border-bottom: 0.6pt solid #d5dde3; vertical-align: top; }
tr:nth-child(even) td { background: #f4f7f9; }
td.num, th.num { text-align: right; }
figure { margin: 8pt 0 12pt 0; page-break-inside: avoid; text-align: center; }
figure img { border: 0.6pt solid #dde3e8; }
figcaption { font-size: 8.6pt; color: #4a5a66; margin-top: 3pt; font-family: "DejaVu Sans", sans-serif;
             text-align: center; font-style: italic; }
.cover { height: 245mm; display: flex; flex-direction: column; justify-content: center;
         page-break-after: always; }
.cover .rule { height: 4pt; background: #12354f; width: 100%; margin: 14pt 0 18pt 0; }
.cover .kicker { font-family: "DejaVu Sans", sans-serif; font-size: 9.5pt; letter-spacing: 2.2pt;
                 text-transform: uppercase; color: #4a6a82; }
.cover .sub { font-size: 12.5pt; color: #33566e; margin-top: 10pt; font-style: italic; }
.cover .meta { margin-top: 26pt; font-family: "DejaVu Sans", sans-serif; font-size: 9.6pt;
               color: #24343f; }
.cover .meta td { border: none; padding: 3pt 0; background: none !important; }
.cover .meta td:first-child { color: #5d7484; width: 42mm; }
.box { border: 1pt solid #12354f; background: #eef4f8; padding: 8pt 10pt; margin: 10pt 0;
       page-break-inside: avoid; }
.box.warn { border-color: #9c4a2f; background: #fdf2ec; }
.box h4 { margin-top: 0; }
.small { font-size: 8.8pt; color: #4a5a66; }
.kpi { display: flex; gap: 8pt; margin: 10pt 0 12pt 0; page-break-inside: avoid; }
.kpi div { flex: 1; border: 0.8pt solid #c8d5de; border-top: 3pt solid #12354f; padding: 7pt 8pt; }
.kpi .v { font-family: "DejaVu Sans", sans-serif; font-size: 15pt; color: #12354f; font-weight: bold; }
.kpi .l { font-family: "DejaVu Sans", sans-serif; font-size: 8.2pt; color: #4a5a66;
          text-transform: uppercase; letter-spacing: 0.5pt; }
.toc { page-break-after: always; }
.toc ol { list-style: none; padding-left: 0; font-family: "DejaVu Sans", sans-serif; font-size: 10pt; }
.toc li { padding: 3pt 0; border-bottom: 0.5pt dotted #c3ced6; }
.toc li span { color: #5d7484; }
.pagebreak { page-break-before: always; }
.mono { font-family: "DejaVu Sans Mono", monospace; font-size: 8.6pt; background: #f2f5f7;
        padding: 1pt 3pt; }
"""

html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>ML Capstone Project Report</title>
<style>{CSS}</style></head><body>

<div class="cover">
  <div class="kicker">Machine Learning Capstone Project</div>
  <h1>Predicting House Values in California</h1>
  <div class="rule"></div>
  <div class="sub">Regression, classification and clustering on 20,640 census block groups</div>
  <table class="meta">
    <tr><td>Author</td><td>Sara Mohamed<br>Shahd Mohamed</td></tr>
    <tr><td>Dataset</td><td>California Housing (StatLib / Pace &amp; Barry, 1997; Kaggle)</td></tr>
    <tr><td>Tasks</td><td>Linear Regression &middot; Logistic Regression &middot; K-Means Clustering</td></tr>
    <tr><td>Repository</td><td>ML-CapstoneProject (GitHub)</td></tr>
    <tr><td>Google Colab</td><td><b>{COLAB}</b></td></tr>
    <tr><td>Report date</td><td>December 2026</td></tr>
  </table>
</div>

<div class="toc">
  <h2 style="margin-top:0">Contents</h2>
  <ol>
    <li><span>1.</span> Introduction <span>— goal, data, why this dataset</span></li>
    <li><span>2.</span> Data Preprocessing &amp; Exploratory Analysis <span>— cleaning, encoding, scaling, findings</span></li>
    <li><span>3.</span> Modeling and Results <span>— regression, classification, clustering</span></li>
    <li><span>4.</span> Conclusion <span>— best models, challenges, next steps</span></li>
    <li><span>5.</span> Reproducibility and Submission <span>— environment, Colab, GitHub</span></li>
    <li><span>6.</span> References</li>
  </ol>
  <div class="box" style="margin-top:16pt">
    <h4>Summary of results</h4>
    <table>
      <tr><th>Task</th><th>Model</th><th>Main metrics</th></tr>
      <tr><td>Regression</td><td>Linear Regression</td>
          <td>RMSE {money(lin['rmse'])} &middot; MAE {money(lin['mae'])} &middot; R&sup2; {lin['r2']:.3f}</td></tr>
      <tr><td>Classification</td><td>Logistic Regression</td>
          <td>Accuracy {acc*100:.1f}% &middot; Precision {lr['precision']:.3f} &middot; Recall {lr['recall']:.3f} &middot; AUC {lr['roc_auc']:.3f}</td></tr>
      <tr><td>Clustering</td><td>K-Means, K = {clu['k']}</td>
          <td>Silhouette {clu['final_silhouette']:.3f} &middot; 5 market segments</td></tr>
    </table>
    <p class="small" style="margin:0">All figures are measured on a 20% hold-out set of {n_test:,} block groups
    that was never used for fitting. The pipeline is fully reproducible from <span class="mono">src/pipeline.py</span>.</p>
  </div>
</div>

<h2>1. Introduction</h2>

<h3>1.1 Project goal</h3>
<p>The question behind this project is the one a buyer, a lender or a city planner actually asks: <b>what makes
a California neighbourhood expensive, and can we tell in advance?</b> The dataset gives nine facts about each
neighbourhood and one answer to predict, the median house value in dollars.</p>

<p>That single question is answered three ways, because the three answer different things:</p>
<ul>
  <li><b>Regression</b> — predict the exact value in dollars (a number).</li>
  <li><b>Classification</b> — decide whether a neighbourhood is expensive or affordable (a decision).</li>
  <li><b>Clustering</b> — discover what kinds of housing market exist, with no label at all (a segmentation).</li>
</ul>

<p>Together they cover the supervised and unsupervised halves of the course, and they let us compare how much
structure the data really contains. The goal was not the most complex model available, but a pipeline that is
honest, reproducible and explainable end to end.</p>

<h3>1.2 Data description</h3>
<p>The <b>California Housing</b> dataset contains <b>20,640 rows</b>, one per census block group, derived from the
1990 California census. It was distributed through the StatLib repository (Pace &amp; Barry, 1997) and is
published on Kaggle as <i>California Housing Prices</i>. It is public, well documented and, importantly for this
assignment, supports all three task types from a single table.</p>

<table>
  <tr><th>Feature</th><th>Type</th><th>Description</th></tr>
  <tr><td><span class="mono">longitude</span>, <span class="mono">latitude</span></td><td>numeric</td><td>Centre of the block group</td></tr>
  <tr><td><span class="mono">housing_median_age</span></td><td>numeric</td><td>Median age of the houses in the block group</td></tr>
  <tr><td><span class="mono">total_rooms</span>, <span class="mono">total_bedrooms</span></td><td>numeric</td><td>Totals per block group (not per household)</td></tr>
  <tr><td><span class="mono">population</span>, <span class="mono">households</span></td><td>numeric</td><td>People and households in the block group</td></tr>
  <tr><td><span class="mono">median_income</span></td><td>numeric</td><td>Median household income, in tens of thousands of USD</td></tr>
  <tr><td><span class="mono">ocean_proximity</span></td><td>categorical</td><td>&lt;1H OCEAN, INLAND, NEAR OCEAN, NEAR BAY, ISLAND</td></tr>
  <tr><td><b><span class="mono">median_house_value</span></b></td><td>numeric</td><td><b>Target</b> — median house value in USD</td></tr>
</table>

<p>Two properties of the data shape everything that follows. First, the target is <b>hard-capped at $500,001</b>:
992 block groups sit at exactly that value because the source data was clipped, so no model can distinguish
between them and the very top of the price range is unreachable. Second, the rows are <b>geographically
correlated</b> — neighbouring block groups are similar — which means a random 80/20 split is optimistic
relative to predicting a genuinely new region. Both points are revisited in the results and the conclusion.</p>

<h2>2. Data Preprocessing &amp; Exploratory Analysis</h2>

<h3>2.1 Initial inspection</h3>
<p>The raw CSV is committed untouched as <span class="mono">data/housing_raw.csv</span> so every number in this
report can be traced to the original download. Loading it gives 20,640 rows × 10 columns: nine features and the
target. There are <b>no duplicate rows</b> and exactly one column with missing data — <span class="mono">total_bedrooms</span>,
missing in <b>207 rows (1.0%)</b>.</p>

<h3>2.2 Cleaning and preparation</h3>

<h4>Missing values</h4>
<p>The 207 missing <span class="mono">total_bedrooms</span> values were imputed with the <b>column median</b>
(537.0). The median was chosen over the mean because the column is strongly right-skewed — a handful of block
groups report thousands of bedrooms — and the mean is pulled upward by those few rows while the median is not.
The alternative, dropping the rows, was rejected because 20,640 block groups is the whole population of the
dataset and clustering benefits from every row; at 1% of the data the numerical difference between the two
choices is negligible, but imputation keeps the sample complete.</p>

<h4>Encoding the categorical feature</h4>
<p><span class="mono">ocean_proximity</span> is nominal text with five levels. It was <b>one-hot encoded</b>, with
one level (<span class="mono">&lt;1H OCEAN</span>) dropped as the reference category to avoid perfect
collinearity with the intercept. Label encoding was explicitly rejected: assigning <span class="mono">INLAND = 0</span>
and <span class="mono">NEAR BAY = 1</span> would invent an ordering and a numeric distance between categories
that do not exist, and a linear model would read them as real.</p>

<h4>Feature engineering</h4>
<p><span class="mono">total_rooms</span>, <span class="mono">total_bedrooms</span> and <span class="mono">population</span>
count whole block groups, so they largely measure <i>how large</i> the area is rather than how expensive it is.
Three ratios convert them into per-household measures:</p>
<ul>
  <li><span class="mono">rooms_per_household</span> = total_rooms / households — the size of an average home;</li>
  <li><span class="mono">bedrooms_per_room</span> = total_bedrooms / total_rooms — a proxy for home type;</li>
  <li><span class="mono">population_per_household</span> = population / households — crowding.</li>
</ul>
<p>This was the cheapest improvement in the project. <span class="mono">bedrooms_per_room</span> correlates
−0.26 with the target, signal that none of the raw counts carried.</p>

<h4>Outliers</h4>
<p>The box plots show many outliers in <span class="mono">median_income</span> and
<span class="mono">median_house_value</span>. They were <b>kept deliberately</b>. They correspond to real places
(Beverly Hills, Atherton, the hills above Los Angeles) and they are precisely what a price model must predict;
capping or removing them would improve the metrics while making the model worse at its job. The cost is visible
in the linear model's errors, which is the honest way to report it.</p>

<h3>2.3 Scaling and splitting</h3>
<p>The data was split <b>80/20</b> with <span class="mono">random_state=42</span>, giving
<b>16,512 training</b> and <b>4,128 test</b> block groups; the same split is reused in every notebook so results
are directly comparable. <b>Scaling came after the split</b>: <span class="mono">StandardScaler</span> was fitted
on the training rows only and then applied to the test rows. Fitting it on the full dataset would leak the test
set's mean and standard deviation into training and make the scores mildly optimistic.</p>
<p>Scaling is required at all because K-Means minimises Euclidean distance and logistic regression optimises a
gradient: without it, <span class="mono">total_rooms</span> (hundreds to thousands) would dominate
<span class="mono">median_income</span> (1–15) purely through its units.</p>

<h3>2.4 Key findings from the exploratory analysis</h3>

{fig("01_target_distribution.png", "Figure 1 — Distribution of the target. Right-skewed, with a hard cap at $500,001 (992 block groups).")}

<p>The target is <b>right-skewed</b>: mean {money(overall['dataset']['target_mean'])}, median
{money(overall['dataset']['target_median'])}, standard deviation {money(overall['dataset']['target_std'])},
range $14,999 to $500,001. The spike at the top of the distribution is the cap, not a real market feature, and
it is the single most important limitation in the dataset: those 992 rows are indistinguishable to any model,
so error at the top of the range can never fall to zero.</p>

{fig("02_correlation_heatmap.png", "Figure 2 — Correlation matrix of the numeric and encoded features.")}

<p><b><span class="mono">median_income</span> is by far the strongest single predictor, with a correlation of
0.69</b> with house value. Latitude and longitude carry substantial negative correlations (−0.14 and −0.05),
which understates their importance because the relationship is geographic rather than linear. The engineered
<span class="mono">bedrooms_per_room</span> reaches −0.26, confirming that the ratio features earn their place.</p>

{fig("03_geography_scatter.png", "Figure 3 — Every block group plotted on the California map, coloured by median house value.")}

<p>The map is the most informative single picture in the project. Expensive block groups trace the coastline —
Los Angeles, the Bay Area, San Diego — while the interior and the Central Valley are uniformly cheaper. Latitude
and longitude are therefore not merely coordinates: they encode access to the coast and to job centres, which is
why they are kept as features and why they produce clean clusters in section 3.3.</p>

{fig("04_income_vs_value.png", "Figure 4 — House value against median income, coloured by ocean proximity.")}

<p>Value rises with income in a strikingly linear way, and the horizontal band at the top is the $500k cap
again. The colouring shows a second effect the correlation matrix hides: at the same income, coastal block
groups sit above inland ones, so the effect of income depends on location — an interaction a linear model
cannot express and a tree can.</p>

{fig("05_boxplots.png", "Figure 5 — Box plots of the main numeric variables, showing the extent of the outliers.")}

<h2>3. Modeling and Results</h2>
<p>All three models are evaluated on the same 4,128-row hold-out set. Nothing in this section was used to fit
anything: the test rows were seen once, at scoring time.</p>

<h3>3.1 Regression — predicting house value with Linear Regression</h3>

<h4>Method</h4>
<p>Linear regression fits <i>ŷ = β₀ + β₁x₁ + … + βₙxₙ</i>, choosing the coefficients that minimise the sum of
squared errors on the training set. Features were standardised first, so each coefficient reads as
<i>dollars per one standard deviation</i> of that feature — directly comparable across features of different
units. The model has 12 inputs after encoding and engineering.</p>

<h4>Results</h4>
<table>
  <tr><th>Metric</th><th class="num">Train</th><th class="num">Test (hold-out)</th><th>Interpretation</th></tr>
  <tr><td>MSE</td><td class="num">{lin['train']['mse']:,.0f}</td><td class="num">{lin['mse']:,.0f}</td>
      <td>Mean squared error in squared dollars — convenient, not readable</td></tr>
  <tr><td>RMSE</td><td class="num">{money(lin['train']['rmse'])}</td><td class="num"><b>{money(lin['rmse'])}</b></td>
      <td>Typical error, back in dollars</td></tr>
  <tr><td>MAE</td><td class="num">{money(lin['train']['mae'])}</td><td class="num">{money(lin['mae'])}</td>
      <td>Average absolute error; lower than RMSE because RMSE punishes large misses harder</td></tr>
  <tr><td>R&sup2;</td><td class="num">{lin['train']['r2']:.3f}</td><td class="num"><b>{lin['r2']:.3f}</b></td>
      <td>Proportion of variance in house value explained by the model</td></tr>
</table>

<p><b>Interpreting the R&sup2; of {lin['r2']:.3f}.</b> R&sup2; compares the model to the trivial alternative of
always predicting the mean. A mean-only predictor scores 0 and, on this test set, has an RMSE of
{money(reg['baseline_rmse'])}. Our model explains <b>{lin['r2']*100:.1f}% of the variation in house value</b> and
cuts that error to {money(lin['rmse'])} — a {100*(1-lin['rmse']/reg['baseline_rmse']):.1f}% reduction. The
remaining {(1-lin['r2'])*100:.0f}% is not a modelling failure: it is information the dataset does not contain —
the condition of the building, the school district, the exact street, the view. Nine census columns cannot
recover it.</p>

<p><b>Overfitting check.</b> Training R&sup2; ({lin['train']['r2']:.3f}) sits close to test R&sup2;
({lin['r2']:.3f}). A linear model with 12 features has very little capacity to memorise, so this small gap is
expected and healthy; a large gap would have indicated the opposite problem.</p>

{fig("06_predicted_vs_actual.png", "Figure 6 — Predicted against actual value on the test set. The dashed line is perfect prediction.", "78%")}

<p>The cloud follows the diagonal but is wide, and it bends flat at the right edge: the model cannot reach the
$500k+ values because the data is capped there, so the most expensive block groups are systematically
under-predicted. This is a property of the data, visible in the plot, rather than a tuning error.</p>

{fig("07_residuals.png", "Figure 7 — Residual distribution (left) and residuals against fitted values (right).")}

<p>Residuals are centred almost exactly on zero (mean {money(MEAN_RESID)}, standard deviation
{money(STD_RESID)}), so the model is not systematically biased up or down, but they are right-skewed, and the fan
shape in the right-hand panel shows errors growing with price.
That is what an additive model does to a multiplicative process: price behaves roughly like income times a
multiple, and a linear fit in price space cannot reproduce it.</p>

{fig("08_regression_coefficients.png", "Figure 8 — Standardised coefficients: the dollar effect of one standard deviation of each feature.", "82%")}

<p>The coefficients are the interpretable part of this model. One standard deviation more
<span class="mono">median_income</span> is worth about <b>+{money(reg['coefficients']['median_income'])}</b>, by
far the largest effect. <span class="mono">bedrooms_per_room</span> is negative
({money(reg['coefficients']['bedrooms_per_room'])}): more bedrooms per room means smaller, cheaper housing. The
<span class="mono">INLAND</span> indicator is worth about
{money(reg['coefficients']['ocean_proximity_INLAND'])} relative to the coastal reference category.</p>

<h4>Comparison with stronger models</h4>
<table>
  <tr><th>Model</th><th class="num">RMSE</th><th class="num">MAE</th><th class="num">R&sup2;</th></tr>
  <tr><td>Mean baseline</td><td class="num">{money(reg['baseline_rmse'])}</td>
      <td class="num">{money(comp_reg['Mean baseline']['mae'])}</td><td class="num">0.000</td></tr>
  <tr><td><b>Linear Regression</b> (reported model)</td><td class="num"><b>{money(lin['rmse'])}</b></td>
      <td class="num">{money(lin['mae'])}</td><td class="num"><b>{lin['r2']:.3f}</b></td></tr>
  <tr><td>Ridge (alpha = 1)</td><td class="num">{money(ridge['rmse'])}</td>
      <td class="num">{money(ridge['mae'])}</td><td class="num">{ridge['r2']:.3f}</td></tr>
  <tr><td>Decision Tree (depth 8)</td><td class="num">{money(comp_reg['Decision Tree (depth 8)']['rmse'])}</td>
      <td class="num">{money(comp_reg['Decision Tree (depth 8)']['mae'])}</td>
      <td class="num">{comp_reg['Decision Tree (depth 8)']['r2']:.3f}</td></tr>
  <tr><td>Gradient Boosting</td><td class="num">{money(gb['rmse'])}</td>
      <td class="num">{money(gb['mae'])}</td><td class="num">{gb['r2']:.3f}</td></tr>
</table>

<p>Two conclusions matter here. First, <b>Ridge is identical to ordinary least squares</b>
(R&sup2; {ridge['r2']:.3f} vs {lin['r2']:.3f}), which tells us the linear model's shortfall is <b>bias, not
variance</b>: the coefficients are already stable, so no amount of regularisation will help and only a different
model class will. Second, gradient boosting reaches <b>R&sup2; {gb['r2']:.3f}</b> and
{money(gb['rmse'])} RMSE on exactly the same features, a {100*(1-gb['rmse']/lin['rmse']):.0f}% reduction in
error. The gain comes from non-linearities and interactions — value rises with income, but the slope depends on
location — that a linear model structurally cannot represent.</p>

<h3>3.2 Classification — expensive or affordable, with Logistic Regression</h3>

<h4>Defining the binary target</h4>
<p>The dataset contains no label column, so one is derived from the target:</p>
<div class="box"><b>high_value = 1 if median_house_value &gt; $200,000, else 0.</b>
<p class="small" style="margin:4pt 0 0 0">This splits the data into {cls['positive_share']*100:.1f}% positive and
{(1-cls['positive_share'])*100:.1f}% negative — two large classes, neither of them a rare event — and it asks a
question a real user would ask: <i>is this an expensive market or an affordable one?</i> The threshold sits near
the median ($179.7k), so it is not an arbitrary cut at the edge of the distribution.</p></div>

<p><b>The leakage trap.</b> Because the label is a threshold of <span class="mono">median_house_value</span>, that
column must be removed from the feature matrix. Leaving it in would let the model read the answer and report
near-perfect accuracy that means nothing. The notebook drops it explicitly and prints a check confirming the
column is absent.</p>

<h4>Results</h4>
<div class="kpi">
  <div><div class="l">Accuracy</div><div class="v">{acc*100:.1f}%</div></div>
  <div><div class="l">Precision</div><div class="v">{lr['precision']:.3f}</div></div>
  <div><div class="l">Recall</div><div class="v">{lr['recall']:.3f}</div></div>
  <div><div class="l">F1</div><div class="v">{lr['f1']:.3f}</div></div>
  <div><div class="l">ROC-AUC</div><div class="v">{lr['roc_auc']:.3f}</div></div>
</div>

<p>For context, a model that predicted the majority class ("affordable") for every block group would score
<b>{base_acc*100:.1f}%</b> accuracy while being useless. At {acc*100:.1f}% the logistic regression is clearly
learning real structure, and the AUC of {lr['roc_auc']:.3f} confirms it from a different angle: pick one expensive
and one affordable neighbourhood at random and the model ranks the expensive one higher
{lr['roc_auc']*100:.1f}% of the time. Training accuracy is {lr['train_accuracy']*100:.1f}%, so the model is not
overfitted.</p>

{fig("09_confusion_matrix.png", "Figure 9 — Confusion matrix of the logistic regression on the 4,128-row test set.", "62%")}

<h4>Reading the confusion matrix</h4>
<table>
  <tr><th></th><th class="num">Predicted affordable</th><th class="num">Predicted expensive</th><th class="num">Total</th></tr>
  <tr><td><b>Actually affordable</b></td><td class="num">{tn:,} (TN)</td><td class="num">{fp:,} (FP)</td><td class="num">{tn+fp:,}</td></tr>
  <tr><td><b>Actually expensive</b></td><td class="num">{fn:,} (FN)</td><td class="num">{tp:,} (TP)</td><td class="num">{fn+tp:,}</td></tr>
  <tr><td><b>Total</b></td><td class="num">{tn+fn:,}</td><td class="num">{fp+tp:,}</td><td class="num">{n_test:,}</td></tr>
</table>

<ul>
  <li><b>True positives {tp:,}</b> — expensive areas correctly flagged. The model recovers
      {lr['recall']*100:.1f}% of all {fn+tp:,} expensive block groups.</li>
  <li><b>False positives {fp:,}</b> — affordable areas wrongly flagged as expensive. When the model says
      "expensive" it is right {lr['precision']*100:.1f}% of the time.</li>
  <li><b>False negatives {fn:,}</b> — expensive areas missed.</li>
  <li><b>True negatives {tn:,}</b> — affordable areas correctly identified.</li>
</ul>

<p>The errors are <b>balanced</b> ({fp:,} false alarms against {fn:,} misses), which is what a sensible default
threshold looks like on a roughly balanced problem. A lopsided matrix — for example almost no false negatives and
hundreds of false positives — would mean the model had collapsed toward the majority class.</p>

<h4>The precision–recall trade-off, in context</h4>
<p>Which error matters depends entirely on who is using the model, and this is the part worth arguing in a viva:</p>
<ul>
  <li>For an <b>agent filtering listings for a buyer</b>, a false positive (an affordable area labelled expensive)
      means the buyer never sees a home they could afford — a missed opportunity. You would lower the threshold
      to raise recall.</li>
  <li>For a <b>bank or insurer screening risk</b>, a false negative (an expensive area treated as cheap) is the
      expensive mistake. You would raise the threshold to raise precision.</li>
</ul>

<table>
  <tr><th>Threshold</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">F1</th><th class="num">Accuracy</th></tr>
"""

import csv
with (RES / "classification_thresholds.csv").open() as fh:
    for row in csv.DictReader(fh):
        t = float(row["threshold"])
        mark = " (default)" if abs(t - 0.5) < 1e-9 else ""
        html += (f"<tr><td>{t:.1f}{mark}</td><td class='num'>{float(row['precision']):.3f}</td>"
                 f"<td class='num'>{float(row['recall']):.3f}</td><td class='num'>{float(row['f1']):.3f}</td>"
                 f"<td class='num'>{float(row['accuracy']):.3f}</td></tr>")

html += f"""</table>

<p>Moving the cut-off from 0.5 to 0.3 lifts recall to about 0.92 while precision falls to about 0.71: the model
catches almost every expensive area at the price of many false alarms. The cut-off is a business decision, not a
modelling one, and being able to say so is worth more than another decimal place of accuracy.</p>

{fig("10_roc_curve.png", "Figure 10 — ROC curve. AUC is threshold-free, so it compares models more fairly than accuracy.", "58%")}

<h4>Comparison with a decision tree</h4>
<table>
  <tr><th>Model</th><th class="num">Accuracy</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">F1</th><th class="num">ROC-AUC</th></tr>
  <tr><td><b>Logistic Regression</b> (reported model)</td><td class="num"><b>{acc:.4f}</b></td>
      <td class="num">{lr['precision']:.4f}</td><td class="num">{lr['recall']:.4f}</td>
      <td class="num">{lr['f1']:.4f}</td><td class="num">{lr['roc_auc']:.4f}</td></tr>
  <tr><td>Decision Tree (depth 6)</td><td class="num">{dt['accuracy']:.4f}</td>
      <td class="num">{dt['precision']:.4f}</td><td class="num">{dt['recall']:.4f}</td>
      <td class="num">{dt['f1']:.4f}</td><td class="num">{dt['roc_auc']:.4f}</td></tr>
</table>

<p>The depth-limited tree is marginally better on every metric (accuracy {(dt['accuracy']-acc)*100:.1f} points
higher), because the true decision boundary is not a straight line. The gap is small, and logistic regression
keeps two real advantages: calibrated probabilities and coefficients that can be read and explained. The
log-odds coefficients tell the same story as the regression — <span class="mono">median_income</span> dominates
(coefficient {cls['coefficients']['median_income']:.2f}), with latitude and longitude next
({cls['coefficients']['latitude']:.2f} and {cls['coefficients']['longitude']:.2f}).</p>

<h3>3.3 Clustering — housing market segments with K-Means</h3>

<h4>Method and feature choice</h4>
<p>Clustering is the only task where the model never sees house value. K-Means partitions the block groups into
K groups by minimising the within-cluster sum of squared distances to each cluster centre, which requires
standardised features so that no column dominates through its units.</p>

<p>Three features were used: <b><span class="mono">median_income</span>, <span class="mono">latitude</span>,
<span class="mono">longitude</span></b>. This was a deliberate choice. Clustering on all twelve features gave a
silhouette of about 0.28 at K = 5 and clusters that were hard to describe, because the many correlated "size"
columns (rooms, bedrooms, population, households) drown out the two signals that actually determine price.
Income and location are the two variables that drove both supervised models, so clusters built from them describe
<b>housing market segments</b> rather than block-group size.</p>

<h4>Choosing K</h4>
{fig("11_elbow_silhouette.png", "Figure 11 — Elbow method (left) and silhouette score (right) against K. The dashed line marks the chosen K = 5.")}

<p>Inertia always falls as K grows, so the elbow is read where the curve stops dropping steeply: that happens at
<b>K = 4–5</b>. The silhouette score — which measures how much closer each point is to its own cluster than to
the nearest other one, from −1 to 1 — is reported alongside as a second opinion, and it deserves an honest
reading: it is <b>highest at K = 2 ({sil['2']:.3f})</b> and declines from there.</p>

<p><b>We choose K = 5</b> for three reasons. The elbow supports it; the silhouette at K = 5
({sil['5']:.3f}) is still respectable; and K = 2 only reproduces the coast/inland split visible in Figure 3 —
true, but far too coarse to be a usable market segmentation. The choice is therefore a judgement call, and the
manual asks for exactly that: the elbow method is a guide, not an oracle, and the selected K must also be
defensible on interpretability.</p>

<h4>Result</h4>
<p>Final model: K = 5, inertia {float(clu['inertia']['5']):,.0f}, <b>silhouette score
{clu['final_silhouette']:.3f}</b> (computed on a random sample of 5,000 rows for speed). A value near 0.39 means
clusters are clearly separated but not perfectly tight — realistic for geographic data, where market segments
fade into one another rather than sitting in isolated blobs.</p>

<table>
  <tr><th>Cluster</th><th>Character</th><th class="num">Mean income</th><th class="num">Mean value</th>
      <th class="num">Mean age</th><th class="num">Rooms / household</th><th class="num">Block groups</th></tr>
"""

labels = {
    "3": "Very wealthy coastal pockets (Malibu, Beverly Hills, Bay Area hills)",
    "1": "Bay Area and Northern California coast",
    "2": "Southern California coastal metro (LA, Orange County, San Diego)",
    "0": "Lower-income Southern California (Inland Empire, desert)",
    "4": "Lower-income Northern California (Central Valley, inland)",
}
for p in profiles:
    c = str(p["cluster"])
    html += (f"<tr><td>{c}</td><td>{labels.get(c, '')}</td><td class='num'>{p['median_income']:.1f}</td>"
             f"<td class='num'>{money(p['house_value'])}</td><td class='num'>{p['house_age']:.0f}</td>"
             f"<td class='num'>{p['rooms_per_household']:.1f}</td>"
             f"<td class='num'>{p['block_groups']:,} ({p['share_of_rows']:.1f}%)</td></tr>")

html += f"""</table>

<p><b>Why these clusters are credible.</b> K-Means was never shown house value, yet the five clusters sort almost
perfectly by it — from {money(profiles[0]['house_value'])} down to {money(profiles[-1]['house_value'])} — and by
income in the same order. That agreement is the validation: a segmentation that recovers an ordering it was
never given is capturing something real. The most expensive cluster is also the smallest
({profiles[0]['block_groups']:,} block groups, {profiles[0]['share_of_rows']:.1f}% of the data), which matches
how luxury coastal housing is distributed in reality.</p>

{fig("12_cluster_map.png", "Figure 12 — The five clusters plotted by longitude and latitude, colour-coded by cluster.", "84%")}

{fig("13_cluster_income_value.png", "Figure 13 — The same clusters in income/value space, showing the economic ordering.", "80%")}

<p>The map shows the split is geographic first — coast versus inland, north versus south — and the income/value
view shows the economic meaning: the clusters stack in bands by income, with the $500k cap visible as the
horizontal line of points at the top. Read together, the algorithm separated the population mainly by income and
used geography to decide where within each band a block group lands.</p>

<p><b>Limitations.</b> K-Means assumes roughly spherical clusters of similar size and forces every block group
into a segment even where markets genuinely blend. The cluster boundaries near Los Angeles and the Bay Area are
therefore softer than the map suggests. DBSCAN, a Gaussian mixture model, or clustering after PCA are the natural
next steps.</p>

<h2>4. Conclusion</h2>

<h3>4.1 Best-performing model for each task</h3>
<table>
  <tr><th>Task</th><th>Best model tested</th><th>Result</th><th>Why</th></tr>
  <tr><td>Regression</td><td>Gradient Boosting</td><td>R&sup2; {gb['r2']:.3f}, RMSE {money(gb['rmse'])}</td>
      <td>Captures the income × location interaction the linear model cannot</td></tr>
  <tr><td>Regression (required)</td><td>Linear Regression</td><td>R&sup2; {lin['r2']:.3f}, RMSE {money(lin['rmse'])}</td>
      <td>Interpretable coefficients; no overfitting; the manual's specified model</td></tr>
  <tr><td>Classification</td><td>Decision Tree (depth 6)</td><td>Accuracy {dt['accuracy']*100:.1f}%, AUC {dt['roc_auc']:.3f}</td>
      <td>Non-linear boundary; slightly ahead of logistic regression on every metric</td></tr>
  <tr><td>Classification (reported)</td><td>Logistic Regression</td><td>Accuracy {acc*100:.1f}%, AUC {lr['roc_auc']:.3f}</td>
      <td>Calibrated probabilities and readable coefficients</td></tr>
  <tr><td>Clustering</td><td>K-Means, K = 5</td><td>Silhouette {clu['final_silhouette']:.3f}</td>
      <td>Five segments that sort by a variable the model never saw</td></tr>
</table>

<h3>4.2 Challenges encountered</h3>
<ol>
  <li><b>The $500k cap.</b> 992 block groups share the maximum value, so no model can distinguish them and the
      top of the price range is systematically under-predicted (visible in Figure 6). This is a data limitation,
      documented rather than hidden.</li>
  <li><b>Skew and outliers.</b> Keeping the real outliers — the right decision for a price model — costs the
      linear model accuracy. Reporting RMSE in dollars next to R&sup2; makes that cost visible instead of
      hiding it behind a single unitless number.</li>
  <li><b>Elbow and silhouette disagreed on K.</b> Silhouette preferred K = 2, the elbow preferred 4–5. Choosing
      K = 5 and explaining the trade-off is more defensible than silently reporting whichever number looked
      better.</li>
  <li><b>Feature choice mattered more than the algorithm in clustering.</b> All twelve features gave weaker,
      less interpretable clusters than three well-chosen ones — a reminder that K-Means cannot compensate for
      redundant inputs.</li>
  <li><b>Geographic autocorrelation.</b> Because neighbouring block groups are similar, a random split is
      optimistic compared with predicting a new region. A spatially blocked split would give a more honest
      estimate of performance on unseen areas.</li>
</ol>

<h3>4.3 Potential next steps</h3>
<ul>
  <li><b>Regression:</b> gradient boosting or a random forest with a proper hyperparameter search
      (cross-validated), and predicting <span class="mono">log(price)</span> — the standard fix for a
      right-skewed target, which usually improves both RMSE and residual behaviour.</li>
  <li><b>Classification:</b> tune the decision threshold to a stated cost function rather than the default 0.5,
      and try class-weighted or calibrated variants.</li>
  <li><b>Clustering:</b> DBSCAN or a Gaussian mixture model for non-spherical segments, and PCA before clustering
      to remove the collinearity among the size features.</li>
  <li><b>Validation:</b> spatially blocked cross-validation, and a temporal split if newer census data is added,
      to test whether the model generalises to genuinely unseen regions.</li>
  <li><b>Ethics and fairness:</b> a model trained on 1990 census data encodes 1990's geography of wealth.
      Any real deployment would need a fairness audit across demographic groups, which this dataset does not
      support directly but which the features (income, location) clearly proxy.</li>
</ul>

<h2>5. Reproducibility and Submission</h2>

<h3>5.1 Environment</h3>
<p>Python 3.10 with <span class="mono">pandas 2.3.3</span>, <span class="mono">numpy 2.2.6</span>,
<span class="mono">scikit-learn 1.7.2</span>, <span class="mono">matplotlib 3.10.9</span>,
<span class="mono">seaborn 0.13.2</span> and <span class="mono">jupyter 1.1.1</span>. Install with
<span class="mono">pip install -r requirements.txt</span>.</p>

<h3>5.2 Repository contents</h3>
<p>The public GitHub repository <span class="mono">ML-CapstoneProject</span> contains
<span class="mono">data/</span> (raw and clean CSVs), <span class="mono">notebooks/</span> (four executed
notebooks), <span class="mono">results/</span> (all figures and metric files),
<span class="mono">src/pipeline.py</span> (one script that reruns everything), <span class="mono">README.md</span>
and this report.</p>

<h3>5.3 How to run</h3>
<ol>
  <li>Clone the repository and create a virtual environment, then
      <span class="mono">pip install -r requirements.txt</span>.</li>
  <li>Run the notebooks in order, <span class="mono">01 → 04</span>, or run
      <span class="mono">python src/pipeline.py</span> to reproduce every figure and metric in about 15 seconds.</li>
  <li>To rebuild this PDF: <span class="mono">python scripts/build_report.py</span>.</li>
</ol>

<div class="box warn">
  <h4>Google Colab notebook</h4>
  <p style="margin:0">The Colab notebook for this project is available at:<br>
  <b style="font-size:11pt">{COLAB}</b><br>
  <span class="small">Sharing is set to "anyone with the link can view" so the grading team can open and run it.
  Notebook <span class="mono">01_eda_preprocessing.ipynb</span> is the entry point; it creates the cleaned dataset
  that notebooks 02–04 use.</span></p>
</div>

<h3>5.4 Reproducibility notes</h3>
<ul>
  <li>All randomness is seeded (<span class="mono">random_state=42</span>): the split, K-Means initialisation and
      the models are identical on every run.</li>
  <li>The raw CSV is committed untouched; every derived file is produced by code, never edited by hand.</li>
  <li>Metrics are written to <span class="mono">results/metrics_*.json</span> so each number in this report can be
      checked without opening a notebook.</li>
  <li>The reported values were produced by executing the notebooks end to end; the same numbers come out of
      <span class="mono">src/pipeline.py</span>.</li>
</ul>

<h2>6. References</h2>
<ol class="small">
  <li>Pace, R. K. and Barry, R. (1997). Sparse Spatial Autoregressions. <i>Statistics &amp; Probability Letters</i>, 33(3), 291–297.</li>
  <li>Géron, A. (2022). <i>Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow</i> (3rd ed.). O'Reilly Media.</li>
  <li>Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. <i>Journal of Machine Learning Research</i>, 12, 2825–2830.</li>
  <li>Kaggle. <i>California Housing Prices</i>. https://www.kaggle.com/datasets/camnugent/california-housing-prices</li>
  <li>scikit-learn developers. <i>User Guide</i>. https://scikit-learn.org/stable/user_guide.html</li>
</ol>

</body></html>
"""

out = ROOT / "report.html"
out.write_text(html, encoding="utf-8")
print(f"wrote {out} ({len(html)/1024:.0f} KB)")

pdf = ROOT / "project_report.pdf"
cmd = ["google-chrome", "--headless", "--disable-gpu", "--no-sandbox", "--no-pdf-header-footer",
       "--virtual-time-budget=12000", f"--print-to-pdf={pdf}", str(out)]
r = subprocess.run(cmd, capture_output=True, text=True)
if r.returncode != 0:
    print(r.stdout[-2000:]); print(r.stderr[-2000:]); sys.exit(1)
print(f"wrote {pdf} ({pdf.stat().st_size/1024:.0f} KB)")
