# Linear regression

✅ **Status:** implemented in `ml-from-scratch` — `linear_regression.py`, with tests.

**Related:** [Cost functions](cost-functions.md) · [Gradient descent](gradient-descent.md) · [Model evaluation](model-evaluation.md) · [Regression vs classification](../foundations/regression-vs-classification.md)

**Source:** [linear_regression.py](https://github.com/NotJeje/ml-from-scratch/blob/main/src/ml_from_scratch/linear_regression.py) · [tests](https://github.com/NotJeje/ml-from-scratch/blob/main/tests/test_linear_regression.py)

---

## 1. The model

Linear regression assumes the output is a straight line in the input:

$$
\hat{y} = f_{w,b}(x) = wx + b
$$

| Symbol | Meaning | Name in code |
|---|---|---|
| $x$ | input feature | `X` (one-dimensional: one feature per example) |
| $\hat{y}$ | prediction | `predictions` |
| $w$ | weight: how much $y$ changes when $x$ changes by 1 | `w` |
| $b$ | bias: the prediction when $x = 0$ (the intercept) | `b` |

$w$ and $b$ are the **parameters** — the two numbers the algorithm learns. Everything else (the data, the learning rate, the number of iterations) is given.

## 2. The cost function

How wrong is a particular $(w, b)$? Add up the squared errors of every example and average:

$$
J(w, b) = \frac{1}{2m}\sum_{i=1}^{m}\left(\hat{y}^{(i)} - y^{(i)}\right)^2
$$

This is **half the mean squared error**. Two conventions hide in the formula:

- $\frac{1}{m}$ — average over the dataset, so the cost does not grow just because there is more data.
- $\frac{1}{2}$ — cosmetic: it cancels with the 2 that appears when you differentiate $x^2$. The minimum is the same place either way.

Lower cost means the line is closer to the points. The goal of training is to **minimize** $J$.

## 3. Deriving the gradients

Gradient descent needs $\frac{\partial J}{\partial w}$ and $\frac{\partial J}{\partial b}$. Start from the cost and use the chain rule, remembering that $\hat{y}^{(i)} = wx^{(i)} + b$:

$$
\frac{\partial J}{\partial w}
= \frac{1}{2m}\sum_i 2\left(\hat{y}^{(i)} - y^{(i)}\right)\cdot\frac{\partial \hat{y}^{(i)}}{\partial w}
= \frac{1}{m}\sum_i\left(\hat{y}^{(i)} - y^{(i)}\right)x^{(i)}
$$

$$
\frac{\partial J}{\partial b}
= \frac{1}{m}\sum_i\left(\hat{y}^{(i)} - y^{(i)}\right)
$$

Both gradients are built from the **error** $\hat{y} - y$: that is why the first thing the code computes is the errors.

## 4. Gradient descent update

$$
w \leftarrow w - \alpha\,\frac{\partial J}{\partial w}, \qquad
b \leftarrow b - \alpha\,\frac{\partial J}{\partial b}
$$

Move each parameter a small step (size $\alpha$, the learning rate) in the direction that reduces the cost.

### From my code

```python
def gradient_descent(X, y, w=0.0, b=0.0, learning_rate=0.01, iterations=1_000):
    X_array, y_array = _validate_xy(X, y)
    m = X_array.size
    costs = []
    for _ in range(iterations):
        errors = (w * X_array + b) - y_array          # ŷ − y for every example
        dw = float(np.dot(errors, X_array) / m)       # (1/m) Σ (ŷ − y)·x
        db = float(np.sum(errors) / m)                # (1/m) Σ (ŷ − y)
        w -= learning_rate * dw
        b -= learning_rate * db
        costs.append(compute_cost(X_array, y_array, w, b))   # cost *after* the update
    return float(w), float(b), costs
```

Three things to notice:

1. The two lines `dw = ...` and `db = ...` **are** the formulas from section 3, line for line.
2. `np.dot(errors, X_array)` replaces a Python loop: it multiplies each error by its $x$ and sums. The original notes from Oct 4 wrote it as `np.sum((y_pred - y) * X)`; the dot product is the same thing vectorized.
3. `costs[0]` is the cost **after the first update**, not the initial cost. To know the starting point you call `compute_cost(X, y, 0, 0)` yourself — the test does exactly that.

The full algorithm is explained in [Gradient descent](gradient-descent.md).

## 5. Prediction

```python
def predict(X, w, b):
    return w * np.asarray(X, dtype=float) + b
```

The model at inference time is one line. Everything "learned" is in the two numbers.

## 6. Result on the demo data

`X = [1, 2, 3, 4, 5]`, `y = [2, 4, 6, 8, 10]`, so the true rule is $y = 2x$ ($w = 2$, $b = 0$).

Initial cost with $w = 0, b = 0$: $J = \frac{1}{10}\sum y_i^2 = \frac{4 + 16 + 36 + 64 + 100}{10} = 22.0$

| Iterations (lr = 0.01) | $w$ | $b$ | Final cost |
|---|---|---|---|
| 10 | 1.3325 | 0.3598 | 1.7945 |
| 100 | 1.8797 | 0.4344 | 0.01717 |
| 1 000 | 1.9738 | 0.0948 | 0.000817 |
| 2 000 | 1.9952 | 0.0175 | 0.0000277 |
| 5 000 | 2.0000 | 0.0001 | ≈ 0 |

My Oct 4 notes recorded the 1 000-iteration row: $w \approx 1.974$, $b \approx 0.095$. The values are close to 2 and 0, and the cost dropped from 22 to under 0.001: the model learned the relationship.

Reading the table:

- **$w$ gets close quickly, $b$ slowly.** The error in $b$ goes 0.095 (1 000 iterations) → 0.0175 (2 000) → 0.0001 (5 000): every extra 1 000 iterations cut it to roughly a fifth. That geometric decay is what gradient descent on a quadratic cost looks like: fast at first, then a long tail.
- **It never becomes exactly 2 and 0.** Each step only moves a fraction of the remaining distance. "Converged" in practice means "close enough".
- The test suite uses 2 000 iterations and accepts $|w - 2| < 0.03$ and $|b| < 0.1$.

## 7. There is also an exact answer

For linear regression with the squared-error cost, the minimum can be computed in one shot with the **normal equation**:

$$
\boldsymbol{\theta} = (A^\top A)^{-1}A^\top y, \qquad A = [\,\mathbf{x}\;\; \mathbf{1}\,]
$$

On the demo data it returns $w = 2.0$, $b \approx 10^{-16}$ immediately. So why bother with gradient descent?

| Normal equation | Gradient descent |
|---|---|
| Exact, no learning rate, one step | Approximate, needs $\alpha$ and iterations |
| Needs $(A^\top A)^{-1}$: $O(n^3)$ in the number of features | Scales to millions of features |
| Only works for this particular linear model | Works for any model with a differentiable cost (logistic regression, neural networks) |

Gradient descent is the one tool that generalizes, so that is what I implemented — and what every other model in the project reuses.

## 8. Limitations of my implementation

- **One feature only.** `X` must be one-dimensional. Multiple features need a vector of weights, `X @ w + b` — which is exactly the form `logistic_regression.py` already uses.
- **No feature scaling.** With features in the thousands, the learning rate 0.01 diverges (see [Gradient descent](gradient-descent.md) §5).
- **Evaluated on the training data.** There is no train/test split in the demo; the cost on the training set is not a measure of generalization.
- **Fixed iterations, no early stopping.**

## 9. Tests

| Test | What it checks |
|---|---|
| `test_compute_cost_initial` | `compute_cost(X, y, 0, 0) == 22.0` — the cost function is correct on a case I can compute by hand |
| `test_gradient_descent_reduces_cost_and_learns_line` | After 2 000 iterations the cost fell and $w \approx 2$, $b \approx 0$ — the learning loop actually learns |
| `test_predict` | `predict([2, 3], 2, 1) == [5, 7]` — inference is a plain line |
| `test_rejects_mismatched_data` | Mismatched `X` and `y` raise `ValueError` — validation works |

## Self-check

1. What do $w$ and $b$ mean geometrically?
2. Why divide the squared error by $2m$? What changes if you drop the $\frac{1}{2}$?
3. Write the update for $w$ and explain what each term is.
4. Why does `costs[0]` not equal 22.0 on the demo data?
5. When would you prefer the normal equation over gradient descent?

<details>
<summary>Answers</summary>

1. $w$ is the slope of the line, $b$ the intercept (the height where $x = 0$).
2. $\frac{1}{m}$ averages over examples so the cost (and gradient) does not depend on dataset size; $\frac{1}{2}$ cancels the 2 from differentiating $x^2$. Without it the gradient doubles and you would need half the learning rate for the same steps; the minimum is identical.
3. $w \leftarrow w - \alpha \cdot \frac{1}{m}\sum(\hat y - y)x$. The sum is the gradient: the average error weighted by $x$. If errors point the same way as $x$, $w$ should shrink; if opposite, grow. $\alpha$ scales the step.
4. Because the cost is appended after the first update, so `costs[0]` is already the improved cost (17.1076). The initial cost is only available by calling `compute_cost` before training.
5. When the feature count is small and there is no need to generalize the optimizer: the normal equation is exact and has no learning rate to tune. For many features, or for non-linear models, gradient descent.
</details>
