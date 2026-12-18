# Data preprocessing

🚧 **Status:** mostly not implemented. What exists in `ml-from-scratch`: pixel scaling (`/ 16`) in the digits loader, label binarization (`target > 0`) in the CSV loader, and input validation. What does not exist: a train/test split outside the neural-network demo, feature scaling, missing-value handling, categorical encoding. The README lists these as explicit future improvements.

**Related:** [pandas](pandas.md) · [Gradient descent](../machine-learning/gradient-descent.md) (why scale matters) · [Model evaluation](../machine-learning/model-evaluation.md) (leakage) · [Logistic regression](../machine-learning/logistic-regression.md)

---

## 1. Why this page exists

A model can only be as good as the arrays it is given. Preprocessing is everything between "a CSV file" and "`X`, `y` that my models accept":

```text
raw CSV ──► missing values ──► categoricals ──► split ──► scale ──► X, y ──► model
```

My loaders today assume the left-most box has already been done by hand. `load_binary_csv` **raises** if a value is missing or non-numeric. That is honest, but it means the heart-disease experiment in the README has no actual pipeline behind it yet.

## 2. The golden rule: no leakage

Anything that **learns from data** — a mean, a standard deviation, a median, a vocabulary — must be computed on the **training set only**, then applied to the test set.

Why: the test set stands in for future, unseen data. If the scaler has already seen the test set's mean and variance, the test set is no longer unseen, and the evaluation is optimistic. This is called **data leakage**, and it is the most common way to fool yourself.

```text
✅  split first ──► compute statistics on train ──► apply to train AND test
❌  compute statistics on everything ──► split
```

Same for imputation (median from train), encoding (categories from train), feature selection (from train), and hyperparameter tuning (use a validation split, not the test set).

## 3. Order of operations

```text
1. inspect                     (info, describe, value_counts — pandas)
2. split X / y                 (keep the label out of every transformation)
3. train/test split            (shuffle with a seed; stratify if classes are imbalanced)
4. missing values              (fit imputer on train)
5. categorical encoding        (fit encoder on train)
6. feature scaling             (fit scaler on train)
7. to_numpy                    (hand-off to the model)
```

Steps 4–6 each produce "something fitted on train, applied to both". Steps 4 and 5 can be swapped; scaling must come after encoding if you one-hot (otherwise the dummy columns get squashed too — usually you leave 0/1 columns alone).

## 4. Missing values

| Strategy | When | Risk |
|---|---|---|
| **Drop rows** (`dropna`) | few missing, lots of data | loses examples; biased if missingness is not random |
| **Drop the column** | mostly missing (e.g. > 50 %) | loses a feature |
| **Impute mean / median** | numeric | shrinks variance; median is robust to outliers |
| **Impute mode** | categorical | |
| **Model-based** (predict the missing value from the others) | when it matters most | complexity; must also be fit on train |
| **Missingness as a feature** | when "missing" is informative (a test not ordered) | add an indicator column |

The UCI Cleveland heart-disease file (`processed.cleveland.data`, 303 rows) encodes missing values as `?` in exactly 6 rows — 4 in `ca` (major vessels coloured) and 2 in `thal`. `pd.read_csv(path, na_values=["?"])` turns them into `NaN`; my `load_binary_csv` would currently raise on them. (The file also has no header row, so `header=None` + the 14 column names are needed; and the `goal` column is 0–4, with 164 zeros and 139 positives, which is why the loader binarizes with `> 0`.)

```python
df = pd.read_csv("data/heart.csv", na_values=["?"])
median = train["ca"].median()                         # train only
train["ca"] = train["ca"].fillna(median)
test["ca"] = test["ca"].fillna(median)                # same number
```

## 5. Feature scaling

### Two standard options

| Method | Formula | Result | Use when |
|---|---|---|---|
| **Standardization** (z-score) | $x' = \dfrac{x - \mu}{\sigma}$ | mean 0, std 1 | default choice; works for gradient descent, K-Means, PCA, anything distance- or gradient-based |
| **Min-max normalization** | $x' = \dfrac{x - x_{\min}}{x_{\max} - x_{\min}}$ | range $[0, 1]$ | when you need a bounded range (pixels, neural nets with sigmoid) |

### Why it matters — the measured version

From [Gradient descent](../machine-learning/gradient-descent.md) §5, same linear-regression data with the inputs multiplied by 1 000:

| Learning rate | Unscaled features | Standardized features |
|---|---|---|
| 0.01 | `nan` | converges perfectly ($w = 1.0$, $b = 0.0$ in standardized space) |
| 1e−6 | `nan` | — |
| 1e−7 | converges | — |

The curvature of the cost is dominated by the large feature, so the stable learning rate shrinks to $\approx 1.7\times10^{-7}$. Standardizing restores the ordinary 0.01. For K-Means the effect is different but just as real: Euclidean distance is dominated by the feature with the largest range, so clustering on unscaled features clusters on that feature alone.

### Doing it without leakage

```python
mean, std = X_train.mean(axis=0), X_train.std(axis=0)   # per feature (column)
X_train_scaled = (X_train - mean) / std
X_test_scaled  = (X_test  - mean) / std                  # train's numbers, applied to test
```

NumPy only; `axis=0` makes it per column. Remember to invert predictions if you also scale $y$: a prediction in standardized units must be mapped back with $\hat y = \hat y' \sigma_y + \mu_y$.

Measured on real data ([Experiments](../practical-learning/experiments.md) §7e): on the raw UCI heart-disease columns, logistic regression at the default learning rate diverges — the loss rises and the probabilities saturate to 0 or 1. Standardized with the training split's statistics, the same code reaches 0.80–0.87 test accuracy depending on the split. The split-and-standardize recipe is written out in the README of `ml-from-scratch`; the library itself still does no scaling.

### What is already in the project

```python
X = digits.data[mask].astype(float) / 16.0      # neural_network.py — min-max scaling by hand
```

The digits are 8-bit grey values in 0–16, so dividing by 16 is a min-max normalization to $[0, 1]$. It is "fit" on nothing — the range 0–16 is a known property of the sensor — so there is no leakage. It is the one preprocessing step in the project.

## 6. Categorical features

Models in the project need numbers. Three kinds of categorical column:

| Kind | Example | Encoding |
|---|---|---|
| **Binary** | `sex` (0/1) | nothing to do |
| **Nominal** (no order) | chest-pain type `cp` (1–4 are labels, not amounts) | **one-hot**: one 0/1 column per category |
| **Ordinal** (ordered) | pain severity mild < moderate < severe | a single integer column keeps the order |

```python
pd.get_dummies(df, columns=["cp"], dtype=int)      # nominal → cp_1, cp_2, cp_3, cp_4
df["pain"] = df["pain"].map({"mild": 0, "moderate": 1, "severe": 2})   # ordinal
```

Pitfall: feeding `cp` as 1–4 into logistic regression tells the model "type 4 is four times type 1", which is meaningless. The heart-disease dataset has several such columns (`cp`, `thal`, `restecg`, `slope`), which is the second reason `load_binary_csv` is not enough for it.

## 7. Labels

| Situation | Treatment | In the project |
|---|---|---|
| Binary as 0/1 | nothing | required by `_validate_data` |
| Binary as 0 / 1–4 (Cleveland `target`) | `y = (y_raw > 0)` | ✅ `load_binary_csv` |
| Digits 0–9, binary problem | keep two classes only | ✅ `np.isin(digits.target, [0, 1])` |
| Multiclass | one-hot or integer class ids | ❌ |
| Text labels | map to integers | ❌ |
| Imbalanced classes | class weights / resampling | ❌ |

Label binarization is the one transformation on $y$ that exists, and it is a form of preprocessing too.

## 8. Outliers and skewed features

- **Outliers** distort means (so standardization), squared losses (MSE) and distances (K-Means). Options: clip (winsorize), drop if clearly wrong, use robust scalers (median / IQR), or use MAE / Huber loss.
- **Skewed features** (income, counts): a log transform `np.log1p(x)` often makes the distribution closer to normal and the relationship more linear.
- Always **look** at histograms before deciding. Not implemented; not planned until a real dataset demands it.

## 9. Class imbalance

If 5 % of examples are positive, a model can reach 95 % accuracy by never predicting positive. Fixes: resample (oversample the minority / undersample the majority), class weights in the loss, choose the threshold by precision/recall instead of accuracy (see [Model evaluation](../machine-learning/model-evaluation.md) §3). Not implemented.

## 10. Input validation (what the project does instead)

Not preprocessing in the usual sense, but the project's way of refusing bad arrays early:

| Check | Where | Error |
|---|---|---|
| `X`/`y` 1-D (linear) or `X` 2-D (others) | `_validate_xy`, `_validate_data`, `_validate_X` | `ValueError` |
| non-empty, matching lengths | same | `ValueError` |
| only finite values (`np.isfinite`) | all three | `ValueError` — rejects `nan`/`inf` |
| labels in {0, 1} | logistic, neural net | `ValueError` |
| `learning_rate > 0`, `iterations > 0`, `1 <= k <= m` | each trainer | `ValueError` |

Validation catches malformed input; preprocessing fixes it. The project has the first and not the second.

## 11. Checklist for the heart-disease experiment

When I get to it, this is the list:

- [ ] `pd.read_csv(..., na_values=["?"])`
- [ ] `info()`, `describe()`, `value_counts()` — understand every column
- [ ] decide which columns are nominal (`cp`, `thal`, …) and one-hot them
- [ ] split 80/20 with a seed **before** anything else; stratify on `target`
- [ ] impute `ca`, `thal` with the **train** median
- [ ] standardize numeric columns with **train** statistics
- [ ] `to_numpy(dtype=float)`, labels to 0/1
- [ ] `gradient_descent(X_train, y_train, …)`, then accuracy / precision / recall on `X_test`
- [ ] record the number in [Experiments](../practical-learning/experiments.md) with the split seed

Until then, the README is right to claim no accuracy.

## Self-check

1. Why must the scaler be fit on the training set only? What is the failure called?
2. Give the measured consequence of not scaling in my gradient-descent experiment.
3. Chest-pain type is coded 1–4. Why is feeding that directly into logistic regression wrong, and what should you do instead?
4. Which preprocessing steps already exist in the project?
5. A column is 60 % missing. Drop the rows, impute, or drop the column?

<details>
<summary>Answers</summary>

1. Because the scaler would learn the test set's mean and variance, so the test set is no longer unseen and the evaluation is optimistic. Data leakage.
2. With features ×1 000, learning rate 0.01 gives `nan`; it converges only below ≈ 1.7e−7, whereas after standardization 0.01 converges perfectly.
3. The model would treat the codes as amounts (type 4 = 4 × type 1). They are nominal labels, so one-hot encode them.
4. Min-max pixel scaling (`/ 16`) in the digits loader, label binarization (`target > 0`) in the CSV loader, and input validation.
5. Drop the column: imputing 60 % of a feature invents most of it, and dropping the rows loses 60 % of the data.
</details>
