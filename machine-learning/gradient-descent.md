# Gradient descent

✅ **Status:** implemented — the optimizer inside `linear_regression.py`, `logistic_regression.py`, and `neural_network.py` (and reinvented in `micrograd.py`).

**Related:** [Cost functions](cost-functions.md) · [Linear regression](linear-regression.md) · [Logistic regression](logistic-regression.md) · [Backpropagation](../deep-learning/backpropagation.md) · [Experiments](../practical-learning/experiments.md)

---

## 1. The idea

Imagine standing on a hill in fog. You want to reach the valley but can only see the ground under your feet. Strategy: feel the slope where you are, take a step downhill, repeat. That is gradient descent.

The **gradient** of the cost $J$ with respect to a parameter is the slope of the cost at the current value of that parameter. A positive slope means the cost goes *up* if the parameter increases, so to go down you move in the *opposite* direction:

$$
w \leftarrow w - \alpha\,\frac{\partial J}{\partial w}
$$

$\alpha$ (the **learning rate**) is the step size. One step per parameter, then recompute the slope from the new position.

## 2. The update in words

| Symbol | Meaning | In code |
|---|---|---|
| $\frac{\partial J}{\partial w}$ | the gradient: how fast $J$ changes when $w$ moves a little | `dw` |
| $\alpha$ | learning rate: how big a step to take | `learning_rate` |
| $w - \alpha \cdot dw$ | new parameter | `w -= learning_rate * dw` |

If the slope is steep, the step is big. If the slope is nearly flat, the step is tiny — the algorithm slows down as it approaches the minimum, by construction.

## 3. The algorithm as implemented

```text
gradient_descent(X, y, w, b, learning_rate, iterations):
    repeat `iterations` times:
        errors    = predictions(X, w, b) − y      # how wrong we are on every example
        dw, db    = gradient(errors, X)           # which direction reduces the cost
        w, b      = w, b  −  learning_rate × (dw, db)   # take the step
        record cost(w, b)
    return w, b, cost history
```

**From my code:** [linear_regression.py](https://github.com/NotJeje/ml-from-scratch/blob/main/src/ml_from_scratch/linear_regression.py) — the loop is 7 lines. Every other model in the project has the same loop with a different `predictions` and `gradient`.

The version here is **batch gradient descent**: each step uses **all** $m$ examples. That makes every step the exact gradient of the cost on the training set, so for a convex cost (linear and logistic regression) the cost falls on **every** iteration, monotonically. If it does not, something is wrong — usually the learning rate.

## 4. The learning rate, measured

Everything above is theory; here is what actually happens on the demo data (`X = [1..5]`, `y = 2X`, 1 000 iterations). This is the experiment from [Experiments](../practical-learning/experiments.md) §2.

| Learning rate | $w$ | $b$ | Final cost | What happened |
|---|---|---|---|---|
| 0.001 | 1.8796 | 0.4345 | 0.0172 | Converging, but slowly: 1 000 steps here ≈ 100 steps at 0.01 |
| 0.01 | 1.9738 | 0.0948 | 0.000817 | Converging — the default |
| 0.05 | 2.0000 | 0.0001 | 1e−9 | Converged |
| 0.1 | 2.0000 | 0.0000 | 4e−17 | Converged fast |
| 0.16 | 2.0000 | 0.0000 | 4e−26 | Converged — close to the edge |
| **0.17** | −135 685 | −37 583 | 1.2e+11 | **Diverged**: each step overshoots and grows |
| 0.18 | −1.5e+53 | −4.2e+52 | 1.5e+107 | Diverged faster |
| 0.5 | nan | nan | nan | Overflow in a handful of steps |

Three regimes:

```text
 cost
  │
  │╲
  │ ╲___
  │     ╲______            too small: converges, but takes forever
  │            ╲────────
  │
  │╲
  │ ╲
  │  ╲
  │   ╲__                     just right: fast, smooth descent
  │      ╲____
  │           ╲──────────
  │
  │╲   ╱╲   ╱╲   ╱╲   ╱╲
  │ ╲ ╱  ╲ ╱  ╲ ╱  ╲ ╱   ╲    too large: overshoots and diverges
  │  ╳    ╳    ╳     ╳
  └────────────────────────── iteration
```

### Why 0.17 and not "some number around there"

For a quadratic cost the stability limit is not a mystery. The cost's curvature is described by the **Hessian** of $J$ with respect to $(w, b)$. For this dataset:

$$
H = \frac{1}{m}\begin{pmatrix}\sum x_i^2 & \sum x_i\\ \sum x_i & m\end{pmatrix}
= \begin{pmatrix}11 & 3\\ 3 & 1\end{pmatrix},
\qquad \lambda_{\max} = 11.83
$$

Batch gradient descent on a quadratic is stable only if

$$
\alpha < \frac{2}{\lambda_{\max}} = 0.169
$$

0.16 is under the limit and converges; 0.17 is over it and diverges. The experiment matches the theory to two decimals. The practical lesson: **the maximum usable learning rate is a property of the data**, which is why the same $\alpha$ works on one dataset and explodes on another.

## 5. Why feature scale matters (measured)

The curvature $\lambda_{\max}$ above grows with the size of the features. Multiply the inputs by 1 000 (`X = [1000, …, 5000]`, `y = 2X`) and the limit becomes $\approx 1.7 \times 10^{-7}$:

| Learning rate (features ×1000) | Result after 1 000 iterations |
|---|---|
| 0.01 (the default) | `nan` — diverges |
| 1e−6 | `nan` — still too big |
| 1e−7 | $w = 2.0000$, $b = 0.0005$ — converges |
| 0.01 **after standardizing** $X$ and $y$ (zero mean, unit variance) | $w = 1.0000$, $b = 0.0000$ — converges perfectly |

In standardized space the true slope is 1 (both axes scaled the same way), and the ordinary learning rate works again. This is the whole reason for feature scaling — see [Data preprocessing](../python-for-ml/data-preprocessing.md). My implementations do **not** scale; it is listed as future work.

The same thing on real data: the UCI heart-disease columns (`age` 29–77, `chol` 126–564, `oldpeak` in tenths) make logistic regression diverge at the default learning rate — the loss rises, the weights blow up to about ±50 and every probability saturates to 0 or 1. Standardized with the training split's statistics, the same code converges (test accuracy 0.80–0.87 depending on the split). Numbers in [Experiments](../practical-learning/experiments.md) §7e.

## 6. Choosing the learning rate

1. Start small (0.01, 0.1) and look at the cost history.
2. Cost falling smoothly and steadily → fine. Falling too slowly → multiply by 3 or 10.
3. Cost going **up** or becoming `nan` → divide by 3 or 10 immediately.
4. Plot the history (`plot_convergence(costs)`): a smooth curve is the goal, a sawtooth is a sign you are near the limit.

Trying values in steps of ×3 (0.001, 0.003, 0.01, 0.03, 0.1, …) is a good habit.

## 7. Variants of gradient descent

| Variant | Examples per step | Gradient quality | Speed per step | In my project |
|---|---|---|---|---|
| **Batch** | all $m$ | exact | slow for big data | Yes (everything) |
| **Stochastic (SGD)** | 1 | noisy | fast, but wanders | No |
| **Mini-batch** | 16–512 typically | noisy but stable | best of both; the standard in deep learning | No |

The update rule does not change between the three; only the subset used to estimate the gradient. Mini-batches are the natural next step for the neural network (see [Challenges and lessons](../practical-learning/challenges-and-lessons.md)).

## 8. When to stop

| Criterion | Meaning | Where used |
|---|---|---|
| Fixed iteration count | run $N$ steps and stop | `gradient_descent(..., iterations=1_000)`, `train(..., epochs=2_000)` |
| Tolerance on movement | stop when the parameters move less than $\varepsilon$ | K-Means: `shift <= tolerance` |
| Cost change | stop when the cost improves by less than $\varepsilon$ | not implemented |
| Gradient norm | stop when $\lVert \nabla J \rVert$ is near zero | not implemented |
| Validation loss | stop when the held-out loss starts rising (early stopping) | not implemented |

Fixed counts are simplest and reproducible; they waste steps once converged and can stop too early on harder problems.

## 9. Convergence and local minima

- For **linear regression** (half-MSE) and **logistic regression** (cross-entropy), the cost is **convex**: one bowl, no local minima. Gradient descent with a small enough $\alpha$ converges to the global minimum.
- For **K-Means** and **neural networks**, the cost is **not convex**. Gradient descent (or Lloyd's iterations) ends in *a* minimum, not necessarily *the* best one, and the result depends on initialization. That is why K-Means uses K-Means++ and the network uses random weights — different runs land in different places.

## 10. The same idea in one line of autograd

In `micrograd.py` I built gradients from a computation graph so that gradient descent needs no hand-derived formulas at all:

```python
for step in range(5):
    loss = (w - 5.0) ** 2
    loss.backward()                     # fills w.grad
    w = Value(w.data - 0.1 * w.grad)    # the same update rule
```

Minimizing $(w - 5)^2$ from $w = 0$ with $\alpha = 0.1$: $w$ goes 0 → 1 → 1.8 → 2.44 → 2.95, loss 25 → 16 → 10.24 → 6.55 → 4.19. The rule never changed; only the way the gradient is obtained. See [Automatic differentiation](../deep-learning/automatic-differentiation.md).

## Self-check

1. Why the **minus** sign in `w -= learning_rate * dw`?
2. On the demo data, which learning rate is better, 0.001 or 0.01? Which is better, 0.1 or 0.17?
3. You double every feature value. What happens to the maximum stable learning rate?
4. Why can the cost go down on *every* iteration in my implementations but not in general?
5. What is the difference between batch and mini-batch gradient descent in terms of the gradient computed?

<details>
<summary>Answers</summary>

1. The gradient points uphill (the direction of increasing cost). To reduce the cost you step the opposite way.
2. 0.01 reaches a lower cost in the same 1 000 iterations. 0.1 converges; 0.17 diverges (limit ≈ 0.169 for this data).
3. The curvature scales with the square of the feature scale, so the limit $\frac{2}{\lambda_{\max}}$ shrinks (by about 4× for doubling, 10⁶× for ×1000). You must lower the learning rate or standardize the features.
4. Because the costs of linear and logistic regression are convex and each step is the exact full-batch gradient. With a non-convex cost or noisy (stochastic) estimates, the cost can rise on some iterations.
5. Batch uses all $m$ examples per step (exact gradient, expensive step); mini-batch uses a random subset (an estimate of the gradient, cheap step, slightly noisy trajectory).
</details>
