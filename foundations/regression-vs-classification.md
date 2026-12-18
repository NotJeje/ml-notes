# Regression vs classification

📝 **Status:** foundations — both are implemented: linear regression (regression), logistic regression and the neural network (binary classification).

**Related:** [Types of machine learning](types-of-machine-learning.md) · [Linear regression](../machine-learning/linear-regression.md) · [Logistic regression](../machine-learning/logistic-regression.md) · [Loss functions](../deep-learning/loss-functions.md)

---

## 1. Continuous vs discrete

Both are supervised learning (labels exist). The difference is the **type of output**:

| | Regression | Classification |
|---|---|---|
| Output | A real number: $\hat y \in \mathbb{R}$ | A category: $\hat y \in \{0, 1\}$ or $\{0, 1, 2, \dots\}$ |
| Examples | House price, temperature, age, demand | Spam / not spam, digit 0–9, healthy / sick |
| "Close" counts? | Yes — predicting 198 000 for a 200 000 house is good | No — "spam" is either right or wrong; a probability of 0.49 vs 0.51 flips the answer |
| Typical cost | Mean squared error | Cross-entropy |
| Typical metrics | MSE, RMSE, MAE, $R^2$ | Accuracy, precision, recall, F1, confusion matrix |
| In my project | `linear_regression.py` | `logistic_regression.py`, `neural_network.py` |

## 2. Examples

| Problem | Type | Output |
|---|---|---|
| Predict tomorrow's temperature | Regression | 27.4 °C |
| Predict whether it will rain | Classification | yes / no |
| Predict a patient's age from an X-ray | Regression | 63 years |
| Predict whether an X-ray shows a fracture | Classification | fracture / no fracture |
| Predict how many units will sell next month | Regression | 1 240 units |
| Predict which of 3 plans a customer will choose | Classification (multiclass) | plan A / B / C |
| Predict a house price *bracket* (cheap / medium / expensive) | Classification | one of three brackets |

The last two rows show that the **same input** can be either: it is the output you choose that decides the type.

## 3. The difference is visible in `predict`

**From my code** — linear regression returns floating-point numbers:

```python
def predict(X, w, b):
    X_array = np.asarray(X, dtype=float)
    return w * X_array + b                       # a FloatArray, e.g. [19.83]

predict(np.array([2, 3]), 2, 1)                  # array([5., 7.])
```

**From my code** — logistic regression returns probabilities first, then integers:

```python
def predict_proba(X, weights, bias):
    return sigmoid(X @ weights + bias)           # a FloatArray in (0, 1), e.g. [0.12, 0.93]

def predict(X, weights, bias, threshold=0.5):
    return (predict_proba(X, weights, bias) >= threshold).astype(int)   # an IntArray, e.g. [0, 1]
```

A classifier almost always produces a **score** (a probability) internally and then **thresholds** it into a class. Keeping the two steps separate matters: the threshold is a decision, not a property of the model (see [Model evaluation](../machine-learning/model-evaluation.md)).

## 4. Why "logistic *regression*" is a classifier

The name is historical: logistic regression *regresses* a probability — it fits a continuous number in $[0, 1]$. But because that probability is almost always thresholded into a class, it is used for classification. The structure of the model is the same as linear regression:

```text
linear regression:     ŷ = w·x + b                  (any real number)
logistic regression:   p = sigmoid(w·x + b)         (squashed into 0..1)
```

So it helps to think of logistic regression as **linear regression + a sigmoid**, used for classification.

## 5. Why the cost must change

You cannot grade a number and a category the same way.

- **Regression** — the natural cost is squared error: $(\hat y - y)^2$ is small when $\hat y$ is close to $y$. Half-MSE in `linear_regression.py`.
- **Classification** — the natural cost is about probabilities: if the truth is $y = 1$ and the model says $p = 0.9$, the loss should be small; if it says $p = 0.1$, large. Binary cross-entropy, $-\log p$ when $y = 1$, does exactly that and grows without bound as the model becomes confidently wrong.

| Truth | Model says | Half-MSE would give | Cross-entropy gives |
|---|---|---|---|
| $y = 1$ | $p = 0.9$ | 0.005 | 0.105 |
| $y = 1$ | $p = 0.5$ | 0.125 | 0.693 |
| $y = 1$ | $p = 0.1$ | 0.405 | 2.303 |

Both agree on the ordering here, but cross-entropy punishes confident mistakes far harder, which is what you want for a decision. Details in [Loss functions](../deep-learning/loss-functions.md).

## 6. Binary, multiclass, multi-label

| Type | Classes | Example | Output layer | In my project |
|---|---|---|---|---|
| **Binary** | 2 | spam / not spam | one sigmoid | Yes (logistic regression, neural network) |
| **Multiclass** | 3+ mutually exclusive | digit 0–9 | softmax over $K$ units | No — listed as future work |
| **Multi-label** | several at once | a photo with both "cat" and "indoors" | one sigmoid per label | No |

Everything in my project is binary classification. Even the neural-network demo, which uses the digits dataset, only keeps the digits 0 and 1:

```python
mask = np.isin(digits.target, [0, 1])      # neural_network.py — two classes only
```

Extending to multiclass means a softmax output and categorical cross-entropy. The backpropagation stays the same shape (see [Backpropagation](../deep-learning/backpropagation.md)).

## 7. How to choose

Ask: **is a wrong answer "a little wrong" or "wrong"?**

- A price of 198 000 instead of 200 000 is a little wrong → regression.
- "Dog" instead of "cat" is simply wrong → classification.
- Predicting a number and then binning it into categories is possible (predict the price, then call it "expensive" above a threshold), but it is usually better to train for the output you actually need.

## Self-check

1. Predicting a student's exam score (0–100): regression or classification? What if you predict the letter grade?
2. What does `predict` return in `linear_regression.py` versus `logistic_regression.py`?
3. Why is logistic regression called "regression" if it is used for classification?
4. Your neural network's output is a single sigmoid unit. What kind of classification problems can it solve?

<details>
<summary>Answers</summary>

1. Score: regression (continuous). Letter grade: classification (categories).
2. Linear regression: floating-point predictions, e.g. `array([5., 7.])`. Logistic regression: integer classes, e.g. `array([0, 1])` (the probabilities come from `predict_proba`).
3. Because it fits a continuous quantity — a probability — with a regression-style linear model; the sigmoid just keeps the output in $(0, 1)$. It is used for classification because the probability is thresholded into a class.
4. Binary classification only (two classes). Multiclass needs a softmax output with one unit per class.
</details>
