# pandas

📝 **Status:** notes only — not used in `ml-from-scratch` yet. The project's CSV loader is Python's `csv` module plus NumPy (`load_binary_csv`). This page is the preparation for replacing that with a real data pipeline.

**Related:** [NumPy](numpy.md) · [Data preprocessing](data-preprocessing.md) · [Logistic regression](../machine-learning/logistic-regression.md) (the heart-disease loader)

**Docs:** [pandas — 10 minutes to pandas](https://pandas.pydata.org/docs/user_guide/10min.html)

---

## 1. Why I will need it

NumPy arrays are all-numbers, all-one-type, rectangular. Real datasets are not:

| Real data problem | What NumPy alone does | What pandas does |
|---|---|---|
| A column of text (`"typical"`, `"asymptomatic"`) | `np.array` makes strings; math fails | `object` / `category` dtype, then encode |
| Missing values | my loader raises `ValueError("CSV must contain numeric, non-missing values.")` | `NaN` + `isna`, `fillna`, `dropna` |
| Mixed types per column | impossible without a structured dtype | each column has its own dtype |
| Row and column labels | none | index and column names |
| Quick summaries | write them yourself | `describe`, `groupby` |

The heart-disease dataset has all of the above: categorical chest-pain codes, a missing-value convention, and a target. My loader handles it only if the CSV is already clean and numeric. pandas is the step before that.

## 2. The two core objects

- **`Series`** — one typed column with an index.
- **`DataFrame`** — a table: a set of `Series` sharing an index. Columns have names and types.

```python
import pandas as pd
df = pd.read_csv("data/heart.csv")    # DataFrame
type(df["age"])                        # pandas.Series — one column
```

## 3. Reading and inspecting

```python
df = pd.read_csv("data/heart.csv")   # also: sep, header, usecols, dtype, na_values
df.head()            # first 5 rows
df.shape             # (rows, columns)
df.info()            # column names, non-null counts, dtypes, memory
df.describe()        # count, mean, std, min, quartiles, max per numeric column
df.dtypes            # dtype per column
df["target"].value_counts()   # class balance — always look at this for classification
```

On a five-row toy CSV with one missing `chol`:

```text
>>> df.info()
 #   Column  Non-Null Count  Dtype
 0   age     5 non-null      int64
 1   sex     5 non-null      int64
 2   cp      5 non-null      int64
 3   chol    4 non-null      float64   ← the missing value turned an int column float
 4   target  5 non-null      int64
```

That one `4 non-null` is the whole reason to look at `info()` before anything else.

## 4. Selecting

```python
df["age"]                       # Series
df[["age", "chol"]]             # DataFrame with two columns
df.loc[0, "age"]                # by label: row label, column name → 63
df.iloc[0, 0]                   # by integer position → 63
df[df["target"] == 1]           # boolean mask: only the sick patients
df[(df["age"] > 50) & (df["target"] == 0)]   # combine masks with & / | (not `and`/`or`), each in parentheses
df.drop(columns=["target"])     # everything except the label column
```

## 5. Missing values

```python
df.isna().sum()                                  # how many NaN per column
df = df.dropna()                                 # drop rows with any NaN (fine if few)
df["chol"] = df["chol"].fillna(df["chol"].median())   # impute with the median (robust to outliers)
```

Rule from [Data preprocessing](data-preprocessing.md): compute the median on the **training** split and apply it to both splits.

## 6. New columns

```python
df["ratio"] = df["chol"] / df["age"]     # vectorized, like NumPy
df.loc[df["age"] < 40, "young"] = 1      # conditional assignment
df["young"] = df["young"].fillna(0)
```

## 7. Grouping

```python
df.groupby("target")["age"].mean()       # average age per class
df.groupby("target").mean(numeric_only=True)   # every numeric column per class
```

```text
target
0    52.000000
1    58.333333
Name: age, dtype: float64
```

This is the one-line version of "is age different between the classes?", the first question to ask of any classification dataset.

## 8. Categorical columns

```python
pd.get_dummies(df, columns=["cp"], dtype=int)   # one-hot encode: cp_1, cp_2, cp_3, cp_4 as 0/1
df["sex"].map({0: "female", 1: "male"})          # label → meaning (for reading, not for the model)
```

One-hot encoding is the right move for **nominal** categories (no order). For **ordinal** ones (e.g. a pain scale) a single integer column keeps the order.

## 9. Back to NumPy

Models in `ml-from-scratch` take arrays. The hand-off is one method:

```python
X = df.drop(columns=["target"]).to_numpy(dtype=float)   # (m, n)
y = df["target"].to_numpy(dtype=float)                  # (m,)
```

After this, `gradient_descent(X, y, …)` from `logistic_regression.py` runs unchanged. (Check the shapes: `X` must be 2-D, `y` 1-D with only 0/1 — the validation helper will tell you.)

## 10. Splitting and saving

```python
import numpy as np
rng = np.random.default_rng(42)
idx = rng.permutation(len(df))
split = int(0.8 * len(df))
train, test = df.iloc[idx[:split]], df.iloc[idx[split:]]   # iloc for positional indexing
df.to_csv("heart_clean.csv", index=False)                 # index=False: don't write the row labels
```

`pd.read_csv` also understands `index_col`, `na_values=["?"]` (the UCI heart dataset marks missing values with `?`), and `dtype`. My `load_binary_csv` does not — it would raise on a `?`. That is the concrete gap pandas closes.

## 11. The pipeline I want, end to end

```text
read_csv ──► info / describe ──► handle missing ──► encode categoricals ──► split 80/20
                                                                       │
                                            scale features (fit on train) ◄┘
                                                                       │
                                                        to_numpy ──► train / evaluate
```

Only the last box exists today. Everything before it is [Data preprocessing](data-preprocessing.md), and it is the next thing to build.

## Self-check

1. Name three things pandas does that my `load_binary_csv` cannot.
2. Why did the `chol` column become `float64` in the example?
3. How do you select the rows where `target == 1`? Where `age > 50` **and** `target == 0`?
4. Why `iloc` rather than `loc` when splitting with a permutation?
5. How do you hand a DataFrame to `gradient_descent`?

<details>
<summary>Answers</summary>

1. Text/categorical columns, missing values (NaN with imputation), per-column types; also labels, summaries (`describe`, `groupby`) and `na_values` conventions.
2. Because it contained a missing value; NaN needs a float dtype, so the whole integer column was promoted to `float64`.
3. `df[df["target"] == 1]`; `df[(df["age"] > 50) & (df["target"] == 0)]`.
4. Because the permutation produces integer positions, not row labels. `loc` would look up labels 4, 0, 1…; `iloc` takes positions.
5. `X = df.drop(columns=["target"]).to_numpy(dtype=float)`, `y = df["target"].to_numpy(dtype=float)`, then call it with those arrays.
</details>
