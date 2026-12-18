# Experiments

📝 **Status:** lab notebook. Every number quoted in these notes was produced by running `ml-from-scratch` on the setup stated next to it. Re-run them with the snippet at the bottom.

**Related:** [Implementation notes](implementation-notes.md) · [Gradient descent](../machine-learning/gradient-descent.md) · [Linear regression](../machine-learning/linear-regression.md) · [Logistic regression](../machine-learning/logistic-regression.md) · [K-Means](../machine-learning/k-means.md) · [Neural networks](../deep-learning/neural-networks.md)

**Environment:** Python 3.13, NumPy 2.5, from the repository root with `PYTHONPATH=src`. Seeds are fixed in the code, so these numbers reproduce exactly.

---

## How to read this page

Each experiment is: **question → setup → result → what it means**. Where a result is already explained in a topic page, the "what it means" links there instead of repeating it.

Notation: lr = learning rate, "cost" = the training cost returned by the trainer, "iters" = iterations / epochs.

## 1. How many iterations does linear regression need?

**Question:** with lr = 0.01, how close do $w$ and $b$ get to the true $2$ and $0$, and how fast?

**Setup:** `X = [1..5]`, `y = 2X`, `gradient_descent(X, y, learning_rate=0.01, iterations=…)`. Initial cost (w = b = 0): **22.0**.

| Iterations | $w$ | $b$ | Cost after the last update |
|---|---|---|---|
| 1 | 0.2200 | 0.0600 | 17.1076 |
| 10 | 1.3325 | 0.3598 | 1.7945 |
| 100 | 1.8797 | 0.4344 | 0.01717 |
| 1 000 | 1.9738 | 0.0948 | 0.000817 |
| 2 000 | 1.9952 | 0.0175 | 0.0000277 |
| 5 000 | 2.0000 | 0.0001 | ≈ 0 |
| 10 000 | 2.0000 | 0.0000 | ≈ 0 |

**What it means:** fast at first, then a long geometric tail. $w$ is within 2 % after 100 iterations; $b$ takes 5 000 to reach 0.0001. See [Linear regression](../machine-learning/linear-regression.md) §6.

## 2. Learning-rate sweep (linear regression)

**Question:** what happens as the learning rate grows?

**Setup:** same data, 1 000 iterations, lr varied.

| lr | $w$ | $b$ | Final cost | Regime |
|---|---|---|---|---|
| 0.001 | 1.8796 | 0.4345 | 0.0172 | slow |
| 0.01 | 1.9738 | 0.0948 | 0.000817 | converging |
| 0.05 | 2.0000 | 0.0001 | 1.0e−9 | converged |
| 0.1 | 2.0000 | 0.0000 | 3.7e−17 | converged |
| 0.15 | 2.0000 | 0.0000 | 1.2e−24 | converged |
| 0.16 | 2.0000 | 0.0000 | 3.7e−26 | converged — near the edge |
| 0.17 | −135 685 | −37 583 | 1.2e+11 | **diverged** |
| 0.18 | −1.5e+53 | −4.2e+52 | 1.5e+107 | diverged |
| 0.2 | −6.0e+270 | −1.7e+269 | 2.3e+272 | diverged |
| 0.5 | nan | nan | nan | overflow within a few steps |

**Theory check:** Hessian of the cost $= \begin{pmatrix}11 & 3\\ 3 & 1\end{pmatrix}$, $\lambda_{\max} = 11.83$, so the stability limit is $2/\lambda_{\max} = 0.169$. 0.16 converges, 0.17 diverges. Experiment and theory agree to two decimals.

**What it means:** there is a sharp edge, and it is a property of the data, not of the algorithm. See [Gradient descent](../machine-learning/gradient-descent.md) §4.

## 3. Feature scale (linear regression)

**Question:** the same problem with features ×1 000 — what happens to the usable learning rate?

**Setup:** `X = [1000, …, 5000]`, `y = 2X`, 1 000 iterations.

| Preprocessing | lr | Result |
|---|---|---|
| none | 0.01 | nan |
| none | 1e−6 | nan |
| none | 1e−7 | $w = 2.0000$, $b = 0.0005$ — converges |
| standardize $X$ and $y$ (zero mean, unit std) | 0.01 | $w = 1.0000$, $b = 0.0000$ — converges perfectly |

**What it means:** $\lambda_{\max}$ scales with the square of the feature scale, so the limit drops from 0.169 to $\approx 1.7\times10^{-7}$. Standardization brings it back. See [Gradient descent](../machine-learning/gradient-descent.md) §5 and [Data preprocessing](../python-for-ml/data-preprocessing.md) §5.

## 4. Logistic regression

### 4a. Separable one-feature toy (the unit test)

**Setup:** `X = [[−2], [−1], [1], [2]]`, `y = [0, 0, 1, 1]`, lr 0.2, 1 000 iterations.

| | Value |
|---|---|
| Initial loss | 0.6931 |
| Final loss | 0.0048 |
| $w$, $b$ | 4.657, ≈ 0 |
| Accuracy | 1.0 |
| Probabilities | 0.00009, 0.0094, 0.9906, 0.99991 |

### 4b. Synthetic two-feature demo (`main()`)

**Setup:** seed 42; 400 points from `normal((400, 2))`; true weights `[2.0, −1.5]`; labels **sampled** from the true probabilities (45 % positive); lr 0.2, 2 000 iterations.

| | Value |
|---|---|
| Initial loss | 0.6931 |
| Final loss (2 000 iters) | 0.3868 |
| Final loss (1 000 iters) | 0.3868 — already converged |
| Learned weights / bias | [2.356, −1.740] / −0.38 |
| Training accuracy | 0.833 |
| Accuracy of the *true* weights on the same sample | 0.810 |

**What it means:** the learned model is in the right neighbourhood of the true weights. The 0.833 vs 0.810 is *not* evidence that the learned model is better: it is measured on its own training data, while the true weights are an out-of-sample baseline. The gap between them (about 2 points) is a rough picture of how much noise the model fit. See [Logistic regression](../machine-learning/logistic-regression.md) §8.

## 5. K-Means

**Setup:** seed 7; three blobs of 100 points at (−3, −2), (0, 3), (3, −1), spread 0.6; `kmeans(X, k=3)` (seed 42).

| | Value |
|---|---|
| Iterations | 2 |
| Inertia (first iteration → last) | 179.45 → 179.45 |
| Cluster sizes | 100 / 100 / 100 |
| Learned centroids | (−3.09, −2.07), (−0.05, 2.95), (3.02, −1.24) |

**Initialization robustness:** seeds 0–4 all give inertia 179.449.

**Elbow (same data, default seed):**

| $k$ | Inertia | Iterations |
|---|---|---|
| 2 | 1 527.8 | 3 |
| 3 | 179.4 | 2 |
| 4 | 157.7 | 10 |
| 5 | 141.1 | 10 |

**What it means:** with well-separated blobs, K-Means++ makes the result independent of the seed and the elbow is unmistakable. See [K-Means](../machine-learning/k-means.md) §4–5.

## 6. Neural network on XOR

**Setup:** `X = [[0,0],[0,1],[1,0],[1,1]]`, `y = [0,1,1,0]`, 5 000 epochs; `hidden_size`, `learning_rate`, init as listed.

| Variant | Loss first → last | Accuracy | Probabilities |
|---|---|---|---|
| hidden 8, lr 0.3, seed 7 (the unit test) | 0.7268 → 0.0010 | 1.000 | 0.0003, 0.9991, 0.9987, 0.0014 |
| hidden 8, lr 0.3, **zero** weights | 0.6931 → 0.6931 | 0.500 | — |
| hidden **1**, lr 0.3, seed 7 | — → 0.4787 | 0.750 | — |
| **logistic regression** on XOR, lr 0.5, 5 000 iters | 0.6931 → 0.6931 | 0.500 | all exactly 0.5 |

**What it means:** the hidden layer is necessary (logistic regression cannot move), needs random initialization (zero init is frozen), and needs enough width (one unit is not enough for XOR). See [Neural networks](../deep-learning/neural-networks.md) §1, §5.

**Digits 0 vs 1 (`main()`, optional `digits` extra):** test accuracy **1.000** on 72 held-out images (288 train), identical on a second run. Environment: clean `pip install -e ".[digits]"`, Python 3.13, NumPy 2.5.5, scikit-learn 1.10.0. See [Neural networks](../deep-learning/neural-networks.md) §5.

## 7. Metrics on the models above

### 7a. Regression metrics (linear regression, 2 000 iterations, same five points)

| MSE | RMSE | MAE | $R^2$ |
|---|---|---|---|
| 0.000055 | 0.0074 | 0.0064 | 0.999993 |

Half-MSE (the training cost) is 0.0000277 = MSE / 2. These measure fit on the training points, not generalization. See [Model evaluation](../machine-learning/model-evaluation.md) §2.

### 7b. The accuracy paradox

100 patients, 1 sick, a model that predicts "healthy" for everyone: **accuracy 0.99**, recall 0, precision undefined. See [Model evaluation](../machine-learning/model-evaluation.md) §3.

### 7c. Threshold sweep (logistic demo 4b, trained model, training data)

| Threshold | Precision | Recall | Accuracy |
|---|---|---|---|
| 0.3 | 0.710 | 0.883 | 0.785 |
| 0.5 | 0.812 | 0.817 | 0.833 |
| 0.7 | 0.891 | 0.639 | 0.802 |

Raising the threshold trades recall for precision. See [Model evaluation](../machine-learning/model-evaluation.md) §3.

### 7d. Closed-form solution (normal equation)

`np.linalg.lstsq` on the demo data gives $w = 2.0$, $b = 1.0\times10^{-16}$ in one step. See [Linear regression](../machine-learning/linear-regression.md) §7.

### 7e. The heart-disease CSV, end to end (real data)

**Setup:** the UCI Cleveland file (`processed.cleveland.data`, 303 rows) with its 6 `?` rows removed and a header added → `data/heart.csv`, 297 rows, 13 features, 137 positive / 160 negative. Loaded with `load_binary_csv`, split 80/20 (237 / 60) with `np.random.default_rng(seed).permutation`, logistic regression at lr 0.1 for 1 000 iterations. This is the recipe in the project README; the preprocessing is done by hand, not in the library.

| Features | Split seed | Loss first → last | Train accuracy | Test accuracy |
|---|---|---|---|---|
| raw | 42 | 15.59 → 13.26 | 0.612 | 0.617 |
| raw, lr 0.001 | 42 | 2.32 → 5.37 | 0.599 | 0.617 |
| standardized (train statistics) | 42 | 0.657 → 0.351 | 0.861 | **0.867** |
| standardized | 0 | 0.657 → 0.333 | 0.852 | **0.800** |
| standardized | 7 | 0.657 → 0.342 | 0.861 | **0.800** |

**What it means:** on the raw columns the loss *rises*, the weights blow up to about ±50, every predicted probability saturates to exactly 0 or 1, and the model over-predicts the positive class (43 of 60 against 30 real positives) — the feature-scale problem from §3, on real data. Standardized, the same code and learning rate converge to 0.80–0.87 test accuracy, and the spread between seeds is the reason the project README refuses to claim a single number: with 60 test rows, one example is worth 1.7 points. See [Data preprocessing](../python-for-ml/data-preprocessing.md) §5.

## 8. Micrograd

**Gradient checks** (from the unit tests and one extra case):

| Expression | Value | Gradients | Expected |
|---|---|---|---|
| `a * b + a`, a = 2, b = 3 | 8.0 | a.grad = 4.0, b.grad = 2.0 | $b + 1 = 4$, $a = 2$ ✓ |
| `x.tanh()`, x = 0.5 | 0.462117 | x.grad = 0.786448 | $1 - \tanh^2(0.5) = 0.786448$ ✓ |
| `p * p`, p = 3 | 9.0 | p.grad = 6.0 | $2p = 6$ ✓ (accumulation over two paths) |

**Tiny gradient descent** on $(w - 5)^2$ from $w = 0$, lr 0.1, with `Value`:

| step | w | loss | w.grad |
|---|---|---|---|
| 0 | 0.0000 | 25.0000 | −10.0 |
| 1 | 1.0000 | 16.0000 | −8.0 |
| 2 | 1.8000 | 10.2400 | −6.4 |
| 3 | 2.4400 | 6.5536 | −5.12 |
| 4 | 2.9520 | 4.1943 | −4.096 |

`w.grad` equals $2(w-5)$ at every step although the engine never saw that formula. See [Automatic differentiation](../deep-learning/automatic-differentiation.md) §3, §5.

## 9. Numerical details worth remembering

| Fact | Value |
|---|---|
| `sigmoid(0)` | 0.5 |
| `sigmoid(±10)` | 0.99996 / 0.000045 |
| `tanh(±2)` | ±0.964 (derivative 0.071 there) |
| `np.exp(709)` / `np.exp(710)` | 8.2e307 / `inf` — why `sigmoid` clips at ±500 |
| `−log(p)` for p = 0.9 / 0.5 / 0.1 / 0.01 / 1e−15 | 0.105 / 0.693 / 2.303 / 4.605 / 34.54 — why `compute_cost` clips at 1e−15 |
| initial cost, linear demo | 22.0 |
| initial loss, any binary classifier | $\ln 2 = 0.6931$ |

## 10. Test suite

```text
python -m pytest -q      →  11 passed in 0.76s
```

4 linear regression, 2 logistic regression, 2 K-Means, 1 neural network, 2 micrograd.

## Reproducing everything

Save as `experiments.py` in the repository root (next to `pyproject.toml`) and run `PYTHONPATH=src python experiments.py` (or `python -m experiments` after `pip install -e .`).

```python
"""Reproduce the numbers in ml-notes/practical-learning/experiments.md."""
import numpy as np
from ml_from_scratch.linear_regression import compute_cost, gradient_descent
from ml_from_scratch.logistic_regression import accuracy_score, compute_cost as log_cost, gradient_descent as log_gd, predict, sigmoid
from ml_from_scratch.kmeans import kmeans
from ml_from_scratch.neural_network import TwoLayerNeuralNetwork
from ml_from_scratch.micrograd import Value

X = np.arange(1, 6, dtype=float); y = 2 * X
print("§1", compute_cost(X, y, 0, 0), [(it, *gradient_descent(X, y, learning_rate=0.01, iterations=it)[:2]) for it in (100, 1000, 2000, 5000)])
print("§2", [(lr, gradient_descent(X, y, learning_rate=lr, iterations=1000)[2][-1]) for lr in (0.01, 0.16, 0.17)])
Xb = X * 1000; yb = 2 * Xb
print("§3", gradient_descent(Xb, yb, learning_rate=0.01, iterations=1000)[2][-1], gradient_descent(Xb, yb, learning_rate=1e-7, iterations=1000)[:2])
rng = np.random.default_rng(42); Xl = rng.normal(size=(400, 2))
yl = (rng.random(400) < sigmoid(Xl @ np.array([2.0, -1.5]))).astype(float)
wl, bl, losses = log_gd(Xl, yl, learning_rate=0.2, iterations=2000)
print("§4", log_cost(Xl, yl, np.zeros(2), 0.0), losses[-1], wl, bl, accuracy_score(yl, predict(Xl, wl, bl)))
rng = np.random.default_rng(7)
Xk = np.vstack([rng.normal(loc=c, scale=0.6, size=(100, 2)) for c in ((-3, -2), (0, 3), (3, -1))])
print("§5", [(k, kmeans(Xk, k=k)[2][-1], len(kmeans(Xk, k=k)[2])) for k in (2, 3, 4, 5)])
Xx = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float); yx = np.array([0, 1, 1, 0])
model = TwoLayerNeuralNetwork(2, hidden_size=8, learning_rate=0.3, random_state=7)
h = model.train(Xx, yx, epochs=5000)
print("§6", h[0], h[-1], np.mean(model.predict(Xx) == yx), model.predict_proba(Xx))
a = Value(2.0); b = Value(3.0); c = a * b + a; c.backward()
print("§8", c.data, a.grad, b.grad)
```

(The line for §3 prints `nan` for the unscaled run — that is the result, not an error. NumPy may emit a RuntimeWarning about overflow; the point of the experiment is exactly that overflow.)
