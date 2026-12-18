# Cost functions

✅ **Status:** implemented — half-MSE (`linear_regression.py`), binary cross-entropy (`logistic_regression.py`, `neural_network.py`), inertia (`kmeans.py`).

**Related:** [Gradient descent](gradient-descent.md) · [Linear regression](linear-regression.md) · [Logistic regression](logistic-regression.md) · [K-Means](k-means.md) · [Loss functions](../deep-learning/loss-functions.md)

---

## 1. What a cost function is

A **cost function** $J$ takes the model's parameters and returns one number: how badly the model does on the whole training set. It is the **definition of "better"**. Training is nothing more than searching for parameters that make $J$ small.

A good cost function is:

| Property | Why it matters |
|---|---|
| **Low when the model is right** | It has to agree with what I actually care about |
| **Differentiable** | Gradient descent needs a slope |
| **Ideally convex** | Then there is a single minimum and gradient descent finds it |
| **Cheap to compute** | It is evaluated on every iteration |

Two words that are often swapped:

- **Loss** — the error on **one** example: $\mathcal{L}(\hat{y}^{(i)}, y^{(i)})$.
- **Cost** — the **average** loss over the training set: $J = \frac{1}{m}\sum_i \mathcal{L}^{(i)}$.

In my code everything is called `compute_cost` and all of them average over $m$.

## 2. Half mean-squared error (linear regression)

$$
J(w, b) = \frac{1}{2m}\sum_{i=1}^{m}\left(\hat{y}^{(i)} - y^{(i)}\right)^2
$$

```python
def compute_cost(X, y, w, b):
    predictions = w * X_array + b
    return float(np.sum((predictions - y_array) ** 2) / (2 * X_array.size))
```

- Squaring removes the sign (negative and positive errors do not cancel) and punishes big errors more than small ones.
- $\frac{1}{m}$ averages; $\frac{1}{2}$ cancels later when differentiating.

**Check by hand:** for the demo data with $w = b = 0$, every prediction is 0, so $J = \frac{1}{10}\sum y_i^2 = \frac{220}{10} = 22.0$. The test `assert np.isclose(compute_cost(X, y, 0, 0), 22.0)` relies on that.

## 3. Binary cross-entropy (logistic regression and the neural network)

$$
J(\mathbf{w}, b) = -\frac{1}{m}\sum_{i=1}^{m}\Big[y^{(i)}\log\hat{p}^{(i)} + (1 - y^{(i)})\log(1 - \hat{p}^{(i)})\Big]
$$

```python
p = np.clip(probabilities, 1e-15, 1 - 1e-15)
loss = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
```

The intuition: it is the negative logarithm of the probability the model assigned to the correct answer. For $y = 1$:

| $\hat p$ | Loss | Reading |
|---|---|---|
| 0.9 | 0.105 | confident and right → cheap |
| 0.5 | 0.693 | undecided → $\ln 2$ |
| 0.1 | 2.303 | confident and wrong → expensive |
| 0.01 | 4.605 | very confident and very wrong → very expensive |
| 1e−15 | 34.54 | the floor set by clipping |

**Why not squared error for classification?** Two reasons. (1) Squared error barely changes when a wrong prediction is *very* wrong: going from $\hat p = 0.01$ to $\hat p = 0.0001$ changes the squared error by about 0.01 but the cross-entropy by 4.6. You want the gradient to be large precisely when the model is confidently wrong. (2) Squared error on a sigmoid output is not convex, so gradient descent can get stuck; cross-entropy with a sigmoid is convex.

**Bonus:** the gradient of cross-entropy with respect to the sigmoid's input is just $(\hat p - y)$. The $\sigma(1 - \sigma)$ term cancels, which is why the logistic-regression gradient has the same clean form as linear regression (see [Loss functions](../deep-learning/loss-functions.md) §3).

## 4. Inertia (K-Means)

K-Means has no labels, so it cannot compare predictions to the truth. Instead it measures how **tight** the clusters are:

$$
J = \sum_{i=1}^{m}\left\lVert x^{(i)} - \mu_{c(i)}\right\rVert^2
$$

the sum of squared distances from every point to the centroid of its own cluster. Lower inertia = more compact clusters.

```python
updated_distances = np.sum((X_array - new_centroids[labels]) ** 2, axis=1)
history.append(float(updated_distances.sum()))
```

| | Cost functions above | Inertia |
|---|---|---|
| Uses labels | yes | no |
| Averaged over $m$ | yes | no (a sum, not a mean) — so it grows with dataset size |
| Minimized by | gradient descent | moving centroids to the mean of their members |
| Comparable across different $k$ | — | **no**: more centroids always give lower inertia |

The last row is the trap: inertia alone can never choose $k$ for you (see [K-Means](k-means.md) §6).

## 5. Convex or not?

| Model | Cost | Convex? | Consequence |
|---|---|---|---|
| Linear regression | half-MSE | ✅ yes | One global minimum; gradient descent converges with any small enough $\alpha$ |
| Logistic regression | binary cross-entropy | ✅ yes | Same |
| K-Means | inertia | ❌ no | Depends on initialization; many local minima |
| Two-layer network | binary cross-entropy | ❌ no | Depends on initialization, learning rate, architecture |

Cross-entropy is convex for logistic regression (a linear model) but **not** for a neural network (a non-linear one). The cost function is the same; the convexity comes from the model.

## 6. Reading a cost history

Every trainer in the project returns a list with the cost after each iteration. The shape of that list diagnoses the training:

| Shape | Diagnosis | Fix |
|---|---|---|
| Smooth, decreasing, flattening out | Healthy | — |
| Decreasing but very slowly | Learning rate too small | Increase $\alpha$ or iterations |
| Bouncing up and down / increasing | Learning rate too large | Decrease $\alpha$ |
| `nan` or `inf` | Diverged, or `log(0)` | Decrease $\alpha$; clip probabilities |
| Flat from the start | Dead network (zero-initialized weights), saturated activations, or the gradient is exactly zero at the start | Random initialization; check activations |

Real example of the last row: logistic regression trained on XOR from zero weights stays at 0.6931 forever because the gradient there is exactly zero (see [Neural networks](../deep-learning/neural-networks.md) §1).

## 7. The three cost functions side by side

| | Half-MSE | Binary cross-entropy | Inertia |
|---|---|---|---|
| Model | $wx + b$ | $\sigma(\mathbf{w}\cdot\mathbf{x} + b)$ | nearest centroid |
| Needs labels | yes | yes | no |
| Per-example loss | $(\hat y - y)^2 / 2$ | $-\left[y\log\hat p + (1 - y)\log(1 - \hat p)\right]$ | $\lVert x - \mu_c\rVert^2$ |
| Range | $[0, \infty)$ | $[0, \infty)$ | $[0, \infty)$ |
| Value at the untrained start (demo) | 22.0 | 0.6931 ($\ln 2$) | 179.45 after convergence; 179.45 on the first iteration too (K-Means++ already landed well) |
| Code | `compute_cost` in `linear_regression.py` | `compute_cost` in `logistic_regression.py`, `TwoLayerNeuralNetwork.compute_loss` | computed inside `kmeans` |

## Self-check

1. What is the difference between a loss and a cost?
2. Why does `compute_cost(X, y, 0, 0)` return exactly 22.0 on the demo data?
3. A classifier predicts $\hat p = 0.01$ for an example whose true label is 1. What is its cross-entropy loss? Its squared error?
4. Why can't inertia be used to pick the number of clusters?
5. Is binary cross-entropy convex? Why does the neural network still get stuck in local minima?

<details>
<summary>Answers</summary>

1. Loss is the error on one example; cost is the average loss over the training set.
2. With $w = b = 0$ all predictions are 0, so $J = \frac{1}{2m}\sum y_i^2 = \frac{220}{10} = 22$.
3. Cross-entropy: $-\log(0.01) = 4.605$. Squared error: $(0.01 - 1)^2 / 2 = 0.49$.
4. Because adding centroids always lowers inertia: with $k = m$ it is exactly 0. It needs a knee (elbow) or another criterion.
5. Yes, for a linear model (logistic regression). The neural network composes cross-entropy with non-linear layers, which makes the cost as a function of the weights non-convex, so there are many local minima.
</details>
