# Logistic regression

✅ **Status:** implemented in `ml-from-scratch` — `logistic_regression.py`, with tests.

**Related:** [Linear regression](linear-regression.md) · [Gradient descent](gradient-descent.md) · [Loss functions](../deep-learning/loss-functions.md) · [Activation functions](../deep-learning/activation-functions.md) · [Model evaluation](model-evaluation.md)

**Source:** [logistic_regression.py](https://github.com/NotJeje/ml-from-scratch/blob/main/src/ml_from_scratch/logistic_regression.py) · [tests](https://github.com/NotJeje/ml-from-scratch/blob/main/tests/test_logistic_regression.py)

---

## 1. Why linear regression is not enough for classification

Suppose the labels are 0 (healthy) and 1 (sick). Linear regression can output any real number: $-3$, $7.4$, … What does a prediction of $7.4$ mean when the only valid answers are 0 and 1? You would have to invent a rule for turning numbers into classes, and the line would be pulled around by extreme examples. Classification needs a model whose output **is a probability**.

## 2. The sigmoid function

$$
\sigma(z) = \frac{1}{1 + e^{-z}}
$$

| Property | Value |
|---|---|
| Output range | $(0, 1)$ — always a valid probability |
| $\sigma(0)$ | 0.5 |
| $\sigma(2)$ | 0.881 |
| $\sigma(10)$ | 0.99996 |
| $\sigma(-10)$ | 0.000045 |
| Shape | S-curve: flat at both ends, steep in the middle |
| Derivative | $\sigma'(z) = \sigma(z)\,(1 - \sigma(z))$ — this will make the gradient simple |

The extremes show the **saturation** problem: for $|z| > 10$ the output is essentially 0 or 1 and barely changes. The derivative is close to 0 there, so the model learns very little from such examples (more in [Activation functions](../deep-learning/activation-functions.md)).

## 3. The model

Logistic regression is linear regression followed by a sigmoid:

$$
z = \mathbf{w}\cdot\mathbf{x} + b, \qquad \hat{p} = \sigma(z)
$$

Unlike my linear regression, this implementation takes **several features per example**:

| Object | Shape | Meaning |
|---|---|---|
| `X` | $(m, n)$ | $m$ examples, $n$ features |
| `weights` | $(n,)$ | one weight per feature |
| `bias` | scalar | |
| `X @ weights + bias` | $(m,)$ | the score $z$ for every example |
| `sigmoid(...)` | $(m,)$ | the probability for every example |

```python
probabilities = sigmoid(X_array @ weights_array + bias)
```

The decision boundary is where $\hat p = 0.5$, i.e. $z = 0$: a line (or hyperplane) in feature space. Everything on one side is predicted 1, the other side 0.

## 4. The cost: binary cross-entropy

$$
J(\mathbf{w}, b) = -\frac{1}{m}\sum_{i=1}^{m}\Big[\,y^{(i)}\log \hat{p}^{(i)} + (1 - y^{(i)})\log(1 - \hat{p}^{(i)})\,\Big]
$$

Because $y$ is 0 or 1, only one term survives per example:

- If $y = 1$, the loss is $-\log \hat p$: small when $\hat p \to 1$, huge when $\hat p \to 0$.
- If $y = 0$, the loss is $-\log(1 - \hat p)$: the mirror image.

| Truth $y = 1$, model says $\hat p$ | Loss $-\log \hat p$ |
|---|---|
| 0.9 | 0.105 |
| 0.6 | 0.511 |
| 0.5 | 0.693 |
| 0.1 | 2.303 |
| 0.01 | 4.605 |
| 1e-15 | 34.54 |

Being confidently wrong costs far more than being unsure, which is what you want from a classifier's cost. The same formula appears in the neural network; the full story is in [Loss functions](../deep-learning/loss-functions.md).

Note the starting point: with $\mathbf{w} = \mathbf{0}, b = 0$, every $\hat p = 0.5$, so the initial loss is $-\log 0.5 = \ln 2 = 0.693$. My tests use that as the baseline: `assert history[-1] < initial`.

## 5. The gradient

Differentiate with the chain rule and use $\sigma' = \sigma(1 - \sigma)$. The sigmoid's derivative cancels most of the algebra and what remains is remarkably simple:

$$
\frac{\partial J}{\partial w_j} = \frac{1}{m}\sum_{i=1}^{m}\left(\hat{p}^{(i)} - y^{(i)}\right)x_j^{(i)},
\qquad
\frac{\partial J}{\partial b} = \frac{1}{m}\sum_{i=1}^{m}\left(\hat{p}^{(i)} - y^{(i)}\right)
$$

It has **the same form as linear regression**: the error $(\hat p - y)$, averaged, weighted by the features. The only difference is where the prediction comes from (a sigmoid instead of a line). In vector form, $\nabla_{\mathbf{w}} J = \frac{1}{m} X^\top(\hat{\mathbf{p}} - \mathbf{y})$.

## 6. Training

### From my code

```python
def gradient_descent(X, y, learning_rate=0.1, iterations=1_000):
    X_array, y_array = _validate_data(X, y)
    m, n = X_array.shape
    weights = np.zeros(n)
    bias = 0.0
    losses = []
    for _ in range(iterations):
        probabilities = sigmoid(X_array @ weights + bias)   # ŷ = σ(Xw + b)
        errors = probabilities - y_array                    # ŷ − y
        dw = (X_array.T @ errors) / m                       # Xᵀ(ŷ − y) / m  → shape (n,)
        db = float(np.sum(errors) / m)
        weights -= learning_rate * dw
        bias -= learning_rate * db
        losses.append(compute_cost(X_array, y_array, weights, bias))
    return weights, bias, losses
```

`X_array.T @ errors` is the vectorized version of $\sum_i (\hat p_i - y_i)\,x_{ij}$ for every feature $j$ at once.

### Prediction

```python
def predict_proba(X, weights, bias):
    return sigmoid(X @ weights + bias)                   # probabilities

def predict(X, weights, bias, threshold=0.5):
    return (predict_proba(X, weights, bias) >= threshold).astype(int)   # classes
```

The threshold is a separate decision: it does not change the model, only how its probabilities are read out (see [Model evaluation](model-evaluation.md) §4).

## 7. Numerical stability

Two small lines in the code prevent two different disasters:

| Line | Prevents | Why |
|---|---|---|
| `np.clip(z_array, -500, 500)` in `sigmoid` | Overflow in `np.exp(-z)` | `np.exp(709)` is about $8 \times 10^{307}$ (fine); `np.exp(710)` is `inf`. Clipping $z$ to $\pm 500$ keeps the exponential finite while the result is already indistinguishable from 0 or 1 |
| `np.clip(probabilities, 1e-15, 1 - 1e-15)` in `compute_cost` | `log(0)` | If $\hat p$ rounds to exactly 0 for an example with $y = 1$, `np.log(0)` is `-inf` and the whole cost becomes `nan`. Clipping caps the per-example loss at $\approx 34.5$ instead of infinity |

Without these, a confident model on an easy dataset would make the loss explode instead of go to zero.

## 8. Results

### Toy example: one feature, clearly separable

`X = [[-2], [-1], [1], [2]]`, `y = [0, 0, 1, 1]`, lr 0.2, 1 000 iterations.

| | Value |
|---|---|
| Initial loss ($w = 0, b = 0$) | 0.6931 |
| Final loss | 0.0048 |
| Learned $w$, $b$ | 4.657, ≈ 0 |
| Accuracy | 1.0 |
| Probabilities for −2, −1, 1, 2 | 0.00009, 0.0094, 0.9906, 0.99991 |

A large weight makes the sigmoid steep: the four points end up far from the boundary, so the probabilities are near 0 and 1. This is the `test_logistic_training_learns_separable_data` test.

### Synthetic two-feature demo (`main()`)

400 points, two features, true weights $[2.0, -1.5]$, labels **sampled** from the true probabilities (so the data is noisy), lr 0.2, 2 000 iterations.

| | Value |
|---|---|
| Initial loss | 0.6931 |
| Final loss | 0.3868 |
| Learned weights | [2.356, −1.740] (true: [2.0, −1.5]) |
| Learned bias | −0.38 (true: 0) |
| Training accuracy | 0.833 |
| Accuracy of the *true* weights on the same sample | 0.810 |

The learned weights are close to the true ones but not equal — with only 400 noisy points, the sample's own randomness pulls the estimate. The key number is the last row: even the weights that *generated* the data only get 81 % on this sample, because the labels were drawn from probabilities rather than assigned cleanly. So 83 % is not "bad"; the data has a ceiling. It also means that comparing against a known truth is only possible on synthetic data — on real data you never have the last row.

## 9. Loading a real dataset

```python
from ml_from_scratch.logistic_regression import load_binary_csv
X, y = load_binary_csv("data/heart.csv", target_column="target")
```

`load_binary_csv` reads a numeric CSV with Python's `csv` module, treats `target > 0` as disease and `0` as no disease (the convention of the UCI Cleveland heart-disease dataset), and returns validated arrays. It raises if a column is non-numeric or missing.

Honest note: no dataset file is bundled, so the repository claims **no accuracy number** for heart disease. Run as an experiment on the real UCI file (297 rows, split 80/20, features standardized with the training split's statistics), the pipeline reaches 0.80–0.87 test accuracy depending on the split seed — and on the *raw* columns it does not converge at all. The numbers are in [Experiments](../practical-learning/experiments.md) §7e; the recipe is in the project README and in [Data preprocessing](../python-for-ml/data-preprocessing.md); it is not automated in the library.

## 10. Limitations of my implementation

- **Binary only.** Two classes; multiclass needs softmax.
- **No feature scaling**, so the learning rate has to be tuned to the scale of the features.
- **Demo evaluates on the training data** — the 0.833 is not a generalization estimate.
- **Linear decision boundary.** Curved boundaries need feature engineering or a neural network.

## Self-check

1. Why does `sigmoid(0) == 0.5` matter for the *initial* loss?
2. The gradient of logistic regression looks almost identical to that of linear regression. What is the one thing that differs?
3. Why clip `z` before the sigmoid **and** `p` before the log? Are they protecting against the same problem?
4. On the synthetic demo the true weights score 0.810 and the learned ones 0.833 on the training set. Why is the learned model not simply "better"?
5. What would you change to handle three classes?

<details>
<summary>Answers</summary>

1. With zero weights every score is $z = 0$, so every prediction is 0.5 and the loss is $\ln 2 \approx 0.693$ regardless of the data. It is the universal starting point of an untrained binary classifier, which is why the test compares the final loss against it.
2. Where the prediction comes from: $\hat p = \sigma(\mathbf{w}\cdot\mathbf{x} + b)$ instead of $\hat y = wx + b$. The error term and the averaging are the same.
3. No. Clipping `z` stops `np.exp` from overflowing to `inf` (a saturation problem); clipping `p` stops `np.log(0)` from producing `-inf`/`nan` in the loss (a zero-probability problem).
4. Because 0.833 is measured on the same data used to fit, so part of it is fitting the noise. The true weights are not trained on the sample at all, so their 0.810 is an honest out-of-sample number. The learned model may or may not beat it on new data — only a held-out split would tell.
5. Replace the single sigmoid output with a softmax over three units and use categorical cross-entropy; the per-example target becomes one-hot. The gradient for each class score keeps the form $(\hat p_c - y_c)$.
</details>
