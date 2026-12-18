# Activation functions

✅ **Status:** implemented — `tanh` (hidden layer) and `sigmoid` (output) in `neural_network.py`; `tanh`, `relu` and `**` as autograd ops in `micrograd.py`.

**Related:** [Neural networks](neural-networks.md) · [Logistic regression](../machine-learning/logistic-regression.md) · [Backpropagation](backpropagation.md) · [Automatic differentiation](automatic-differentiation.md)

---

## 1. Why non-linearity is the whole point

A neural network without activation functions is still a linear model. Stack any number of linear layers and you get one linear layer:

$$
W_2 (W_1 x) = (W_2 W_1)\,x = W' x
$$

So a "deep" network of purely linear layers could never solve XOR — it would be logistic regression with extra steps. The non-linear activation between layers is what gives a network more power than a line.

The placement in my network:

```text
X ──► linear ──► tanh  ──► linear ──► sigmoid ──► p
                 (hidden)               (output)
```

## 2. Sigmoid

$$
\sigma(z) = \frac{1}{1 + e^{-z}}, \qquad \sigma'(z) = \sigma(z)\,(1 - \sigma(z))
$$

| $z$ | −10 | −2 | 0 | 2 | 10 |
|---|---|---|---|---|---|
| $\sigma(z)$ | 0.000045 | 0.119 | 0.500 | 0.881 | 0.99996 |

- Squashes anything into $(0, 1)$: a probability.
- Maximum derivative 0.25 at $z = 0$, and it goes to 0 at both ends (**saturation**). A saturated unit passes almost no gradient back: this is the **vanishing gradient** problem in deep sigmoid networks.
- Outputs are never negative (not zero-centred), which can make gradients for different parameters move in the same direction.

Use: **output unit for binary classification**, where you want a probability.

## 3. Tanh

$$
\tanh(z) = \frac{e^{z} - e^{-z}}{e^{z} + e^{-z}}, \qquad \tanh'(z) = 1 - \tanh^2(z)
$$

| $z$ | −10 | −2 | 0 | 2 | 10 |
|---|---|---|---|---|---|
| $\tanh(z)$ | −1.000 | −0.964 | 0.000 | 0.964 | 1.000 |
| $\tanh'(z)$ | ≈ 0 | 0.071 | 1.000 | 0.071 | ≈ 0 |

- Range $(-1, 1)$, **zero-centred**, steeper than sigmoid (max derivative 1 at $z = 0$).
- Still saturates at both ends.
- Relation to sigmoid: $\tanh(z) = 2\sigma(2z) - 1$ — a rescaled sigmoid.
- The derivative expressed in terms of the output, $1 - A_1^2$, is what the code uses so it does not need to keep $Z_1$ around: `dZ1 = dA1 * (1 - A1 ** 2)`.

Use: **hidden layers** of small networks (like mine).

## 4. ReLU

$$
\operatorname{ReLU}(z) = \max(0, z), \qquad \operatorname{ReLU}'(z) = \begin{cases}1 & z > 0\\ 0 & z < 0\end{cases}
$$

| $z$ | −10 | −2 | 0 | 2 | 10 |
|---|---|---|---|---|---|
| $\operatorname{ReLU}(z)$ | 0 | 0 | 0 | 2 | 10 |

- Does not saturate for positive $z$: the gradient is a clean 1. That is why it became the default in deep networks — it lets gradients flow through many layers.
- Sparse: half the units (on average) output 0.
- **Dying ReLU:** a unit whose input is always negative outputs 0 and gets 0 gradient, so it can never recover. Variants (Leaky ReLU, ELU) address this.
- Not zero-centred either.

Use: hidden layers of modern deep networks. Not used in my NumPy network; implemented in `micrograd.py` as an exercise.

## 5. Side by side

| | Sigmoid | Tanh | ReLU | Softmax |
|---|---|---|---|---|
| Range | $(0, 1)$ | $(-1, 1)$ | $[0, \infty)$ | $(0, 1)$, sums to 1 |
| Zero-centred | no | yes | no | n/a |
| Derivative | $\sigma(1-\sigma)$, max 0.25 | $1 - \tanh^2$, max 1 | 0 or 1 | Jacobian $\hat p_i(\delta_{ij} - \hat p_j)$ |
| Saturates | both ends | both ends | negative side only | — |
| My use | binary output | hidden layer | autograd op only | not implemented |

## 6. Softmax (for completeness — not implemented)

For multiclass classification with $K$ output units, the softmax turns $K$ scores into a probability distribution:

$$
\hat p_c = \frac{e^{z_c}}{\sum_{j=1}^{K} e^{z_j}}
$$

Every output is in $(0, 1)$ and they sum to 1, so the outputs can be read as "probability of class $c$". With the cross-entropy loss the gradient is again $(\hat p_c - y_c)$ per class — the same tidy form as the sigmoid/BCE pair. Adding a softmax output is how the network would be extended beyond two classes.

## 7. Where the derivatives show up in my code

| Location | Line | Derivative used |
|---|---|---|
| `neural_network.py` `train` | `dZ1 = dA1 * (1 - cache["A1"] ** 2)` | tanh: $1 - A_1^2$ |
| `neural_network.py` `train` | `dZ2 = probabilities - y` | sigmoid + BCE combined: the sigmoid derivative cancels inside the loss derivative |
| `micrograd.py` `tanh` | `self.grad += (1 - t**2) * out.grad` | tanh |
| `micrograd.py` `relu` | `self.grad += (1.0 if self.data > 0 else 0.0) * out.grad` | ReLU |
| `logistic_regression.py` `gradient_descent` | `errors = probabilities - y_array` | sigmoid + BCE combined |

## 8. Choosing an activation

| Situation | Choice | Reason |
|---|---|---|
| Binary output | sigmoid | probability in $(0, 1)$ |
| Multiclass output | softmax | probabilities that sum to 1 |
| Hidden layer, small network / teaching | tanh | zero-centred, smooth, simple derivative |
| Hidden layer, deep network | ReLU (or variant) | no saturation on the positive side, cheap |
| Regression output | none (identity) | the output should be an unbounded number |

## Self-check

1. Why is a network of linear layers with no activations no better than linear regression?
2. What is saturation, and which of the three activations does not saturate for positive inputs?
3. Express tanh's derivative using only the output value. Why is that useful?
4. Why does the output layer use sigmoid rather than tanh in my network?
5. What is a dying ReLU?

<details>
<summary>Answers</summary>

1. The composition of linear maps is a linear map, so the whole network collapses to one linear model with a linear decision boundary.
2. Saturation is when the output flattens at the extremes so the derivative is ≈ 0 and almost no gradient passes through. ReLU does not saturate for positive inputs (its derivative is 1 there).
3. $\tanh'(z) = 1 - \tanh^2(z) = 1 - A^2$ where $A$ is the output. It lets backprop reuse the cached activation instead of the pre-activation.
4. The output must be a probability of the positive class in $(0, 1)$; tanh would give $(-1, 1)$.
5. A ReLU unit whose input is always negative: it outputs 0 and receives 0 gradient, so it can never change and is effectively dead. Leaky ReLU avoids this with a small positive slope for negative inputs.
</details>
