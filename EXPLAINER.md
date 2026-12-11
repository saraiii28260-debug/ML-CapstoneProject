# Plain-language explainer

Read this once before you open the notebooks. It follows the manual step by step, says what each step
does and *why*, and gives you the numbers you need to defend the work out loud.

---

## What the project is about

The dataset describes **20,640 neighbourhoods ("block groups") in California**, from the 1990 US census.
Each row has nine facts about the neighbourhood plus one answer we want to predict: the **median house
value** in dollars. Our question is the one a buyer, a bank or a city planner actually asks: *what makes
a neighbourhood expensive, and can we tell in advance?*

We answer it three ways, which is what the manual asks for:

| Task | Question | Model | Main number |
|---|---|---|---|
| Regression | Exactly how expensive, in dollars? | Linear Regression | R² = 0.597, RMSE ≈ $72.7k |
| Classification | Is this neighbourhood expensive or not? | Logistic Regression | Accuracy 83.6%, AUC 0.914 |
| Clustering | What kinds of market are there? | K-Means (K = 5) | Silhouette 0.39 |

The point of doing all three is that they answer different questions. A regression gives a number, a
classifier gives a decision, and clustering gives you groups you did not know existed.

---

## Part 1 — Getting the data

We use the **California Housing** dataset, originally from the StatLib repository (Pace & Barry, 1997) and
published on Kaggle as *California Housing Prices*. It is public, well documented, and it supports all
three tasks, which is why the manual recommends it.

The raw file is saved untouched as `data/housing_raw.csv`, so every number in the project can be traced
back to the original download. Everything else is generated from it by code.

The repo layout is exactly the one the manual specifies: `data/`, `notebooks/`, `results/`, `README.md`,
`project_report.pdf`.

---

## Part 2 — Cleaning and looking at the data

### Missing values

One column, `total_bedrooms`, is missing in **207 rows** (about 1%). We fill those with the **median** of
the column.

*Why the median and not the mean?* The column has a long right tail (a few block groups have thousands of
bedrooms), and the mean gets dragged up by those few rows while the median does not. It is the standard
choice for skewed data.

*Why fill at all instead of deleting the rows?* At 1% either choice is defensible. Filling keeps all
20,640 neighbourhoods available for clustering, where losing rows would distort the segments.

### The text column

`ocean_proximity` is text: `<1H OCEAN`, `INLAND`, `NEAR OCEAN`, `NEAR BAY`, `ISLAND`. Models need numbers,
so it has to be converted. We use **one-hot encoding** — one yes/no column per category.

*Why not label encoding (INLAND = 0, NEAR BAY = 1, ...)?* Because those numbers would invent an order and a
distance that do not exist. A model given `INLAND = 0` and `NEAR BAY = 1` would treat the difference as
meaningful and comparable to `NEAR OCEAN = 2`. One-hot encoding avoids that entirely. We drop one category
(`<1H OCEAN`) to avoid redundancy — it becomes the reference level that the others are measured against.

### New features

The raw columns `total_rooms`, `total_bedrooms` and `population` count whole neighbourhoods, so they mostly
measure *how big* the area is, not how expensive. We turn them into per-household ratios:

* `rooms_per_household` — the size of an average home
* `bedrooms_per_room` — a proxy for home type; more bedrooms per room tends to mean cheaper housing
* `population_per_household` — crowding

This is the single cheapest improvement in the whole project, and `bedrooms_per_room` ends up with a
correlation of −0.26 with price, which the raw counts did not have.

### Outliers

The box plots show many outliers in income and in price. We **keep** them, and that is a decision you should
be ready to defend: those are real places (Beverly Hills, Atherton) and they are exactly what a model has
to predict. Capping or deleting them would make the metrics look better while making the model worse at the
thing it is for.

### What the data looks like

Four findings worth saying out loud:

1. **Price is capped at $500,001.** 992 neighbourhoods sit at exactly that value because the dataset was
   clipped there. No model can distinguish between them, so this is a hard ceiling on accuracy at the top
   end. This is the single most important data limitation in the project.
2. **Income is the strongest signal**, with a correlation of 0.69 with price.
3. **Geography matters enormously.** Plotted on a map, expensive neighbourhoods trace the coastline (LA,
   the Bay Area, San Diego) and the interior is cheap. Latitude and longitude are not just coordinates
   here; they encode access to the coast and to jobs.
4. **The target is right-skewed**, which is why we report RMSE in dollars and not only R².

### Scaling and splitting

Two rules, both about not cheating:

* **Split first, scale second.** We split 80/20, then fit `StandardScaler` on the training rows only. If you
  fit the scaler on all the data, the test set's mean and standard deviation leak into training and the
  scores become slightly optimistic.
* **Scale at all** because K-Means and logistic regression work with distances and gradients. Without
  scaling, `total_rooms` (in the hundreds) would completely dominate `median_income` (1 to 15).

`random_state=42` fixes the split, so every notebook and every run sees exactly the same 4,128 test rows.

---

## Part 3 — The three models

### 3.1 Regression — Linear Regression

**What it does:** fits a straight-line relationship, `price = b0 + b1·x1 + b2·x2 + ...`, choosing the
coefficients that minimise the squared error on the training data.

**Results on the held-out test set:**

| Metric | Value | What it means |
|---|---|---|
| MSE | 5.28 × 10⁹ | Average squared error. Mathematically convenient, not human-readable. |
| RMSE | **$72,669** | The typical error, in dollars. Predictions are off by about $73k. |
| MAE | $50,889 | The average absolute error. Lower than RMSE because RMSE punishes big misses harder. |
| R² | **0.597** | The model explains ~60% of the variation in house value. |

**How to interpret R² = 0.597:** compare it to the alternatives. A model that always predicts the average
price gets R² = 0. Ours explains 60% of the differences between neighbourhoods. The missing 40% is
information the dataset does not contain — the condition of the building, schools, the exact street, the
view. No amount of tuning recovers it from these nine columns.

**Overfitting check:** training R² is 0.658, test R² is 0.597. A small gap, which is what you expect from a
linear model with 12 features — it has very little capacity to memorise.

**What it learned:** one standard deviation more `median_income` is worth about **+$79k**. Inland location
costs roughly **−$40k** relative to being near the coast. `bedrooms_per_room` is negative: more bedrooms per
room means cheaper housing. These are the numbers to quote if you are asked to interpret the model.

**Honest limitation:** the predicted-vs-actual plot bends flat at the top. The model cannot reach $500k+
because the data is capped there, so the most expensive areas are systematically under-predicted.

**Next step we tested:** gradient boosting reaches R² 0.781 (RMSE $53.6k) on the same features. Ridge
regression is identical to plain linear regression (R² 0.597), which tells you something useful: the gap is
**bias, not variance**. More regularisation will not help; a different model class will. That is exactly the
argument to make when someone asks "why not just tune the linear model?"

### 3.2 Classification — Logistic Regression

**The label.** The dataset has no binary column, so we create one:

> `high_value = 1` if the median house value is above **$200,000**, else 0.

*Why $200k?* It splits the data 42% / 58%, so neither class is rare, and it is a question a real user would
ask: "is this an expensive market or an affordable one?" It also sits near the median ($179.7k), so the
split is not arbitrary.

**The one mistake to avoid:** `median_house_value` must be dropped from the features, because the label is
literally a threshold of it. If you leave it in, accuracy jumps to ~100% and the whole result is worthless.
The notebook prints an explicit check that the column is gone.

**What it does:** models the *probability* that a neighbourhood is expensive, then predicts "expensive" when
that probability passes 0.5.

**Results:**

| Metric | Value |
|---|---|
| Accuracy | **83.6%** |
| Precision | 0.815 |
| Recall | 0.790 |
| F1 | 0.802 |
| ROC-AUC | **0.914** |
| Train accuracy | 84.8% |

**The confusion matrix** (test set, 4,128 neighbourhoods):

|  | Predicted affordable | Predicted expensive |
|---|---|---|
| **Actually affordable** | 2,073 (TN) | 313 (FP) |
| **Actually expensive** | 366 (FN) | 1,376 (TP) |

**How to read it:** the model correctly catches 1,376 of the 1,742 expensive neighbourhoods (79% recall) and
when it says "expensive" it is right 81% of the time. The errors are balanced — 313 false alarms against 366
misses — which is what you want from a 0.5 threshold on a roughly balanced problem. A model that just
guessed "affordable" every time would get 58% accuracy, so 83.6% is real signal.

**The precision/recall trade-off** is the part examiners like to probe. It depends on who is using the model:

* An **agent filtering listings for a buyer**: a false positive (an affordable area labelled expensive) means
  the buyer never sees a home they could afford. That is a *missed opportunity* — so you would push the
  threshold **down** to raise recall.
* A **bank or insurer screening risk**: a false negative (an expensive area treated as cheap) is the costly
  error — so you would push the threshold **up** to raise precision.

The notebook shows the numbers at thresholds 0.3 to 0.7: at 0.3, recall rises to about 0.92 while precision
falls to about 0.71. So the cut-off is a business decision, not a modelling one. Saying that out loud is
worth more than another 0.5% of accuracy.

**Why AUC matters:** 0.914 means that if you pick one expensive and one affordable neighbourhood at random,
the model ranks the expensive one higher 91% of the time. It is a threshold-free summary, so it is a fairer
comparison between models than accuracy.

**Alternative tested:** a depth-6 decision tree scores slightly better (85.0% accuracy, AUC 0.917), because
the real decision boundary is not a straight line. Logistic regression is kept as the primary model because
its probabilities are calibrated and its coefficients are readable.

### 3.3 Clustering — K-Means

**What it does:** groups neighbourhoods by similarity, with **no label at all**. It is the one task where
the model never sees house value.

**Features:** `median_income`, `latitude`, `longitude`. We deliberately did not use all 12 features. With all
of them the silhouette drops to about 0.28 and the clusters become hard to describe, because the many
correlated "size" columns drown out the two signals that matter. Using income and location gives clusters
that correspond to real housing markets.

**Choosing K.** Inertia (the total distance from points to their cluster centre) always falls as K rises, so
we look for the elbow — the point where extra clusters stop buying much. Inertia falls steeply to K = 4 and
then flattens, so the elbow is around **K = 4–5**.

The silhouette score is reported alongside as a second opinion, and it is worth being honest about it: it is
**highest at K = 2 (0.545)** and falls from there. Pure silhouette would pick K = 2 — but K = 2 only splits
California into "coast" and "inland", which is true but too coarse to be useful.

**We choose K = 5** because it is where the elbow sits, it keeps a respectable silhouette (0.39), and it
produces five segments with distinct economic characters. This is the judgement the manual is asking for:
the elbow is a guide, not an oracle, and the choice must be defensible on interpretability too.

**Result:** silhouette **0.39** on a random sample of 5,000 rows. Clusters are clearly separated but not
perfectly tight — realistic for geographic data, where market segments fade into each other.

**The five segments**, ordered by price:

| Cluster | What it is | Mean income | Mean value | Neighbourhoods |
|---|---|---|---|---|
| 3 | Small, very wealthy coastal pockets (Malibu, Beverly Hills, Bay Area hills) | 10.3 | $462k | 606 (2.9%) |
| 1 | Bay Area / Northern California coast | 5.4 | $280k | 3,011 |
| 2 | Southern California coastal metro (LA, Orange County, San Diego) | 5.2 | $264k | 4,534 |
| 0 | Southern inland (Inland Empire, desert) | 2.7 | $165k | 6,969 |
| 4 | Northern inland / Central Valley | 2.7 | $145k | 5,520 |

**Why these clusters are credible:** K-Means never saw house value, yet the five clusters sort almost
perfectly by it. That is the validation. The map shows the split is geographic first (coast vs inland) and
economic second (income bands inside each region).

**Limitations to mention:** K-Means assumes roughly spherical, similar-sized clusters, and it forces every
neighbourhood into a segment even where markets genuinely blend. DBSCAN or a Gaussian mixture model, and
clustering after PCA, are the natural next steps.

---

## Part 4 — Conclusion

**Best model per task:**

* **Regression:** gradient boosting (R² 0.781) if accuracy matters; linear regression (R² 0.597) if you need
  to explain each coefficient. The manual asks for linear regression, so that is the reported model, with
  boosting as the demonstrated improvement.
* **Classification:** decision tree on raw accuracy (85.0%); logistic regression (83.6%, AUC 0.914) when
  calibrated probabilities and interpretability matter.
* **Clustering:** K-Means with K = 5, silhouette 0.39, five interpretable market segments.

**Challenges we hit, and what we did:**

1. The **$500k cap** limits how well any model can do at the top of the range. We documented it instead of
   hiding it.
2. **Skewed features and outliers** hurt linear models. We kept the outliers and used RMSE (in dollars)
   alongside R² so the cost is visible.
3. **The elbow and the silhouette disagreed** on K. We chose the elbow and explained why, rather than
   silently picking the number that looked best.
4. **Choosing features for clustering** mattered more than the algorithm. All 12 features gave worse,
   less interpretable clusters than three well-chosen ones.

**Next steps:** gradient boosting or a random forest for regression; feature crosses and PCA; DBSCAN or GMM
for clustering; and predicting the log of price, which usually helps with right-skewed targets like this one.

---

## If you get asked in a viva

* *Why R² and not just accuracy?* R² is for continuous targets; it says how much of the variance you
  explained, on a 0-to-1 scale where 0 is "predict the mean" and 1 is perfect.
* *Why RMSE next to R²?* R² is unitless; RMSE is in dollars, so it tells a person what the error costs.
* *Why is your test score lower than your train score?* Because the model has not seen the test rows. A small
  gap is healthy; a large gap is overfitting.
* *Did you leak the target?* No: the target is dropped from the feature matrix in every supervised notebook,
  and the scaler is fitted on training rows only.
* *Why is accuracy not enough for the classifier?* Because it hides the error types. The confusion matrix
  shows the model is not just predicting the majority class, and precision/recall show what each kind of
  mistake costs.
* *Why K = 5 when silhouette prefers K = 2?* Because K = 2 only reproduces coast vs inland, and a
  segmentation that coarse has no business use. The elbow agrees with 4–5, and the five segments are
  economically distinct and sort by price they never saw.
* *What would you do with more time?* Gradient boosting, log-transformed target, PCA before clustering, and
  a proper hyperparameter search with cross-validation.
