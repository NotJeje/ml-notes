# Loss functions

✅ **Status:** implemented — binary cross-entropy in `logistic_regression.py` and `neural_network.py`; half-MSE in `linear_regression.py`.

**Related:** [Cost functions](../machine-learning/cost-functions.md) · [Activation functions](activation-functions.md) · [Backpropagation](backpropagation.md) · [Logistic regression](../machine-learning/logistic-regression.md)

---

## 1. What a loss function does

A loss function turns one prediction and its truth into a number: **how bad was this prediction?** Training minimizes the average loss over the training set. The loss is the signal that flows backwards through the network, so its shape decides how well the network learns.

The three I use:

| Loss | Model | Formula (one example) |
|---|---|---|
| Half squared error | linear regression | $\frac{1}{2}(\hat y - y)^2$ |
| Binary cross-entropy | logistic regression, neural network | $-\left[y\log\hat p + (1 - y)\log(1 - \hat p)\right]$ |
| (none — inertia instead) | K-Means | $\lVert x - \mu_c\rVert^2$ |

The first two are covered in depth in [Cost functions](../machine-learning/cost-functions.md); this page goes deeper on cross-entropy, since two of my models depend on it.

## 2. Binary cross-entropy from first principles

### Maximum likelihood

Given a model with parameters $\theta$, how likely is the training data? For one example, if $y = 1$ the likelihood is $\hat p$; if $y = 0$ it is $1 - \hat p$. With $y \in \{0, 1\}$ both cases can be written as one expression:

$$
P(y \mid x;\theta) = \hat p^{\,y}\,(1 - \hat p)^{\,1 - y}
$$

Assuming the examples are independent, the likelihood of the whole dataset is the product over all examples. Products of many small numbers underflow, so take the logarithm — turning the product into a sum:

$$
\log P = \sum_i \Big[y^{(i)}\log\hat p^{(i)} + (1 - y^{(i)})\log(1 - \hat p^{(i)})\Big]
$$

Maximizing this is the same as minimizing its negative, then averaging over $m$ for convenience:

$$
J = -\frac{1}{m}\sum_i \Big[y^{(i)}\log\hat p^{(i)} + (1 - y^{(i)})\log(1 - \hat p^{(i)})\Big]
$$

That is binary cross-entropy: **the negative log-likelihood of the correct labels**. Training the classifier is "choose parameters that make the observed labels as probable as possible".

### Why the logarithm feels right

$-\log \hat p$ for a positive example:

| $\hat p$ | $-\log \hat p$ | Situation |
|---|---|---|
| 0.9 | 0.105 | confident, right |
| 0.6 | 0.511 | mildly right |
| 0.5 | 0.693 | clueless ($\ln 2$) |
| 0.1 | 2.303 | confident, wrong |
| 0.01 | 4.605 | very confident, wrong |
| 1e−15 | 34.54 | the clipped floor |

Going from "unsure" (0.5) to "right" (0.9) saves 0.59; going from "unsure" to "wrong" (0.1) costs 1.61. The curve is asymmetric in exactly the way you want: it punishes confident mistakes.

## 3. The beautiful gradient

For a sigmoid output, $\hat p = \sigma(z)$, the derivative of the cross-entropy loss with respect to the pre-activation $z$ collapses:

$$
\frac{\partial \mathcal{L}}{\partial z}
= \frac{\partial \mathcal{L}}{\partial \hat p}\cdot\frac{\partial \hat p}{\partial z}
= \left(-\frac{y}{\hat p} + \frac{1 - y}{1 - \hat p}\right)\hat p(1 - \hat p)
= -(y(1 - \hat p)) + (1 - y)\hat p
= \hat p - y
$$

The $\hat p(1 - \hat p)$ from the sigmoid's derivative cancels with the denominators of the loss's derivative. What remains is the **error**, and nothing else.

That is why these lines in my code look the way they do:

```python
# logistic_regression.py
errors = probabilities - y_array               # that IS dL/dz for every example
dw = (X_array.T @ errors) / m

# neural_network.py
dZ2 = probabilities - y                        # same thing, as the start of backprop
```

No `sigmoid'` appears anywhere in the backward pass. The same simplification holds for softmax + categorical cross-entropy in multiclass networks, which is why the pair is standard.

## 4. Why not squared error for classification?

| | Squared error on $\hat p$ | Cross-entropy on $\hat p$ |
|---|---|---|
| Gradient w.r.t. $z$ | $(\hat p - y)\,\hat p(1-\hat p)$ — the $\hat p(1 - \hat p)$ factor makes the gradient **vanish when the model is confidently wrong** | $\hat p - y$ — largest exactly when the model is confidently wrong |
| Convexity (linear model) | not convex | convex |
| Interpretation | distance in probability space | negative log-likelihood |

A model that says $\hat p = 0.001$ for a true positive gets a squared-error gradient of about $0.001 \times 1 \times 0.999 \approx 0.001$ — almost no signal to correct a terrible mistake. Cross-entropy gives $0.999$.

## 5. Regression losses

| Loss | Formula | Notes |
|---|---|---|
| MSE / half-MSE | $\frac{1}{2m}\sum(\hat y - y)^2$ | My linear regression; convex; sensitive to outliers (a single big error dominates) |
| MAE | $\frac{1}{m}\sum\lvert\hat y - y\rvert$ | Robust to outliers; gradient is constant in magnitude (±1), non-differentiable at 0 |
| Huber | quadratic near 0, linear far away | Best of both; not implemented |

## 6. Reduction: from losses to a cost

`compute_loss` / `compute_cost` in my code all use the **mean** over the batch (`np.mean` or `/ m`). Dividing by $m$ keeps the gradient's scale independent of dataset size, so the same learning rate behaves the same on 5 examples and 5 000. Summing instead would require a learning rate $m$ times smaller.

## 7. Numerical stability

Cross-entropy contains logarithms of probabilities, and probabilities can underflow to exactly 0 or 1:

| Problem | Guard in my code | Effect |
|---|---|---|
| `np.log(0)` → `-inf` (then `nan` after averaging with `-inf` terms of the other class) | `p = np.clip(p, 1e-15, 1 - 1e-15)` | Loss per example capped at $\approx 34.5$ |
| `np.exp(-z)` overflow | `np.clip(z, -500, 500)` inside `sigmoid` | Keeps the exponential finite (`np.exp(710)` is `inf`) |

Larger libraries compute the same quantities with a **log-sum-exp** trick so that the log and the sigmoid are fused and never evaluated separately. Mine does the simpler thing: clip.

## 8. The same loss in both models

```python
# logistic_regression.compute_cost
loss = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

# TwoLayerNeuralNetwork.compute_loss
return float(-np.mean(y_array * np.log(p) + (1 - y_array) * np.log(1 - p)))
```

Identical formula. The difference between the two models is entirely in how $\hat p$ is produced (a line versus a two-layer network), not in how they are graded.

## Self-check

1. Where does the minus sign in cross-entropy come from?
2. Why does `dZ2 = probabilities - y` have no sigmoid derivative in it?
3. Give two reasons not to use squared error as a classification loss.
4. Why divide the loss by $m$?
5. What breaks without `np.clip(probabilities, 1e-15, 1 - 1e-15)`, and when?

<details>
<summary>Answers</summary>

1. Training minimizes; the likelihood is maximized, so we minimize the negative log-likelihood.
2. The sigmoid's derivative $\hat p(1 - \hat p)$ cancels against the $1/\hat p$ and $1/(1-\hat p)$ terms in the derivative of the loss, leaving $\hat p - y$.
3. Its gradient vanishes when the model is confidently wrong (the $\hat p(1-\hat p)$ factor), and the resulting cost is non-convex even for a linear model.
4. To keep the gradient's scale independent of dataset size, so one learning rate works across datasets of different sizes.
5. A confident wrong prediction can produce $\hat p$ of exactly 0 or 1, `np.log(0)` is `-inf`, and the whole cost becomes `nan`. This happens whenever the model becomes very confident — e.g. on perfectly separable data, where the weights keep growing.
</details>
