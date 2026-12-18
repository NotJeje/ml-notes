# Backpropagation

✅ **Status:** implemented — hand-coded in `TwoLayerNeuralNetwork.train()`; the same rules are built automatically in `micrograd.py`.

**Related:** [Neural networks](neural-networks.md) · [Loss functions](loss-functions.md) · [Activation functions](activation-functions.md) · [Automatic differentiation](automatic-differentiation.md) · [Gradient descent](../machine-learning/gradient-descent.md)

---

## 1. What backpropagation is

Backpropagation is the **chain rule applied systematically** to compute the derivative of the loss with respect to **every** parameter, in one backward sweep through the network.

Without it, you would need one forward pass per parameter to estimate each derivative numerically. With it, one forward pass and one backward pass give you all of them at once. That is what makes training a network with thousands of parameters feasible.

## 2. The chain rule in one picture

If the loss depends on $z$, and $z$ depends on $w$, then:

$$
\frac{\partial L}{\partial w} = \frac{\partial L}{\partial z}\cdot\frac{\partial z}{\partial w}
$$

Read it as: "the gradient arriving from above, times the local derivative". Every step of backpropagation is this one sentence. Gradient flows **backwards** along the same edges the data flowed forwards.

```text
forward:   X ──► Z1 ──► A1 ──► Z2 ──► A2 ──► L
                 (W1,b1)  tanh   (W2,b2)  sigmoid  BCE

backward:  X ◄── dZ1 ◄── dA1 ◄── dZ2 ◄── dA2 ◄── dL
           each ◄── multiplies by the local derivative of the step it came from
```

## 3. Backpropagation through my network, step by step

Forward pass (with $m$ examples, $h$ hidden units):

$$
Z_1 = XW_1 + b_1,\quad A_1 = \tanh Z_1,\quad Z_2 = A_1W_2 + b_2,\quad A_2 = \sigma Z_2,\quad L = \text{BCE}(A_2, y)
$$

Backward pass, from the loss backwards. Each line below is one line of my code.

### Step 1 — start at the output: $\partial L/\partial Z_2$

For sigmoid + binary cross-entropy the derivative with respect to the pre-activation is just the error (derived in [Loss functions](loss-functions.md) §3):

$$
dZ_2 = A_2 - y \qquad \text{shape } (m, 1)
$$

```python
dZ2 = probabilities - y
```

### Step 2 — gradients of the output layer

$Z_2 = A_1 W_2 + b_2$, so $\partial Z_2/\partial W_2 = A_1^\top$ and $\partial Z_2/\partial b_2 = 1$. Multiply the gradient from above by those local derivatives and average over the batch:

$$
dW_2 = \frac{1}{m}A_1^\top\,dZ_2 \;(h, 1), \qquad db_2 = \frac{1}{m}\sum_{\text{rows}} dZ_2 \;(1, 1)
$$

```python
dW2 = cache["A1"].T @ dZ2 / m
db2 = np.sum(dZ2, axis=0, keepdims=True) / m
```

### Step 3 — go back through the output weights: $\partial L/\partial A_1$

$A_1$ affects $Z_2$ through $W_2$: $\partial Z_2/\partial A_1 = W_2^\top$.

$$
dA_1 = dZ_2\,W_2^\top \qquad (m, 1)\cdot(1, h) = (m, h)
$$

```python
dA1 = dZ2 @ self.W2.T
```

### Step 4 — back through tanh: $\partial L/\partial Z_1$

$\tanh'(z) = 1 - \tanh^2 z = 1 - A_1^2$, elementwise:

$$
dZ_1 = dA_1 \odot (1 - A_1^2) \qquad (m, h)
$$

```python
dZ1 = dA1 * (1 - cache["A1"] ** 2)
```

### Step 5 — gradients of the hidden layer

$Z_1 = XW_1 + b_1$:

$$
dW_1 = \frac{1}{m}X^\top dZ_1 \;(n_{in}, h), \qquad db_1 = \frac{1}{m}\sum_{\text{rows}} dZ_1 \;(1, h)
$$

```python
dW1 = cache["X"].T @ dZ1 / m
db1 = np.sum(dZ1, axis=0, keepdims=True) / m
```

### Step 6 — the update

The gradient descent step is identical to linear regression, applied to each parameter:

```python
self.W2 -= self.learning_rate * dW2
self.b2 -= self.learning_rate * db2
self.W1 -= self.learning_rate * dW1
self.b1 -= self.learning_rate * db1
```

## 4. Shapes are the sanity check

Every backward quantity has the same shape as the forward quantity it is a gradient **of**. If a shape does not match, the derivation is wrong.

| Quantity | Shape | Gradient | Shape | How it is computed |
|---|---|---|---|---|
| $X$ | $(m, n_{in})$ | — | — | input, no gradient needed |
| $Z_1$ | $(m, h)$ | $dZ_1$ | $(m, h)$ | $dA_1 \odot (1 - A_1^2)$ |
| $A_1$ | $(m, h)$ | $dA_1$ | $(m, h)$ | $dZ_2\,W_2^\top$ |
| $W_1$ | $(n_{in}, h)$ | $dW_1$ | $(n_{in}, h)$ | $X^\top dZ_1 / m$ |
| $b_1$ | $(1, h)$ | $db_1$ | $(1, h)$ | column sum of $dZ_1$ / m |
| $Z_2$ | $(m, 1)$ | $dZ_2$ | $(m, 1)$ | $A_2 - y$ |
| $A_2$ | $(m, 1)$ | — | — | folded into $dZ_2$ by the sigmoid + BCE shortcut |
| $W_2$ | $(h, 1)$ | $dW_2$ | $(h, 1)$ | $A_1^\top dZ_2 / m$ |
| $b_2$ | $(1, 1)$ | $db_2$ | $(1, 1)$ | column sum of $dZ_2$ / m |

The rule of thumb: a weight matrix gradient is "(input to the layer)ᵀ × (gradient of the layer's pre-activation)", and a bias gradient is "sum the pre-activation gradient over the batch".

## 5. Why the forward pass returns a cache

Backpropagation needs values from the forward pass: $X$ for $dW_1$, $A_1$ for $dW_2$ and $dZ_1$, $A_2$ for $dZ_2$. So `forward()` stores them:

```python
return A2, {"X": X, "Z1": Z1, "A1": A1, "A2": A2}
```

Memory for speed: the alternative is recomputing everything backward.

## 6. Gradient checking

Backpropagation is easy to get wrong with no error message — the network just learns badly. The standard debugging tool is **numerical gradient checking**: approximate each derivative with a finite difference,

$$
\frac{\partial L}{\partial \theta} \approx \frac{L(\theta + \varepsilon) - L(\theta - \varepsilon)}{2\varepsilon}, \qquad \varepsilon = 10^{-5},
$$

and compare with the analytic value. They should agree to several digits.

My project does this indirectly: `micrograd.py` builds the gradients from the computation graph, with no hand derivation, and the tests check its outputs on cases where the answer is known ($a\cdot b + a$, $\tanh$). The same chain-rule rules, written once as `_backward` closures, produce the same gradients that `train()` writes out by hand.

## 7. Things that can go wrong

| Symptom | Likely cause | Where it is visible in my project |
|---|---|---|
| Loss flat from the start | Zero-initialized weights (symmetry) | Ablation: zero init → 0.6931 forever |
| Loss becomes `nan` | Learning rate too high, or `log(0)` | Clipping in `sigmoid` / `compute_loss` |
| Loss decreases very slowly | Saturated activations (vanishing gradient), tiny learning rate | tanh saturates for large $\lvert Z_1 \rvert$ |
| Gradients explode in deep nets | No normalization; large weight scale | Not an issue with two layers |

## 8. What changes for mini-batches and deeper nets

- **Mini-batch:** the same equations with $m$ replaced by the batch size; several updates per epoch instead of one.
- **Deeper:** the same two steps repeated per layer — "multiply by $W^\top$ to go back a layer, multiply by the activation's derivative to go back through the non-linearity".
- **Other activations / losses:** only the local derivatives change. The structure — gradient from above times local derivative — does not.

That is why [automatic differentiation](automatic-differentiation.md) is possible: the backward pass is mechanical.

## Self-check

1. State the chain rule in the form backpropagation uses it.
2. Why does `dZ2 = probabilities - y` not need the sigmoid's derivative?
3. What shape must `dW1` have, and why?
4. Why does `forward()` return a dictionary? Which entries does `train()` actually use?
5. How would you verify your backpropagation without deriving anything on paper?

<details>
<summary>Answers</summary>

1. The derivative of the loss with respect to a parameter equals the gradient arriving from the layer above, multiplied by the local derivative of the operation that parameter participates in.
2. Because the sigmoid's derivative $\hat p(1 - \hat p)$ cancels with the denominators in the derivative of binary cross-entropy, leaving $\hat p - y$.
3. $(n_{in}, h)$ — the same shape as `W1`, because a gradient has the shape of the quantity it is taken with respect to. It is computed as $X^\top dZ_1 / m$: $(n_{in}, m)\cdot(m, h)$.
4. Because backpropagation needs values from the forward pass. `train()` uses `X` (for `dW1`), `A1` (for `dW2` and `dZ1`); `Z1` and `A2` are stored but the backward pass reuses `probabilities` for `A2` and does not need `Z1`.
5. Numerical gradient checking: perturb each parameter by ±ε, measure the loss change, compare with the analytic gradient. Or compute the gradient with an independent autograd engine (`micrograd.py`) and compare.
</details>
