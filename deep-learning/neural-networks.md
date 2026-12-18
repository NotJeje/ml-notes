# Neural networks

✅ **Status:** implemented in `ml-from-scratch` — `neural_network.py` (a two-layer binary classifier), with tests.

**Related:** [Logistic regression](../machine-learning/logistic-regression.md) · [Activation functions](activation-functions.md) · [Loss functions](loss-functions.md) · [Backpropagation](backpropagation.md) · [Automatic differentiation](automatic-differentiation.md)

**Source:** [neural_network.py](https://github.com/NotJeje/ml-from-scratch/blob/main/src/ml_from_scratch/neural_network.py) · [tests](https://github.com/NotJeje/ml-from-scratch/blob/main/tests/test_neural_network.py)

---

## 1. Why a linear model is not enough: XOR

XOR (exclusive or) is 1 when exactly one of the two inputs is 1:

```text
      x2
      1  ● 1        ○ 0        ● = class 1, ○ = class 0
      0  ○ 0        ● 1        no single straight line separates ● from ○
      └─────────────────
         0     1     x1
```

Logistic regression can only draw a straight line through the input space, and no line separates these four points. My measured result — logistic regression trained on XOR for 5 000 iterations — stays at **loss 0.6931, accuracy 0.5, every probability exactly 0.5**. It never moves at all: with zero weights the four gradients cancel exactly, so zero is a stationary point — and on this perfectly symmetric data it is even a local minimum of the loss. More iterations cannot help a model whose shape is wrong.

A neural network fixes this by adding a **hidden layer**: it first learns new features (such as "both inputs are 1" and "both are 0"), and then classifies in that new space, where the problem *is* linearly separable.

## 2. The architecture I implemented

```text
X ──► [ W1, b1 ] ──► z1 ──► tanh ──► A1 ──► [ W2, b2 ] ──► z2 ──► sigmoid ──► A2 = p(y = 1)
 input              layer 1 (hidden,              layer 2 (output,
 (m × n_in)         16/32 units)                  1 unit)
```

| Step | Equation | Shape | Code |
|---|---|---|---|
| Hidden pre-activation | $Z_1 = X W_1 + b_1$ | $(m, n_{in}) \cdot (n_{in}, h) \to (m, h)$ | `Z1 = X @ self.W1 + self.b1` |
| Hidden activation | $A_1 = \tanh(Z_1)$ | $(m, h)$ | `A1 = np.tanh(Z1)` |
| Output pre-activation | $Z_2 = A_1 W_2 + b_2$ | $(m, h) \cdot (h, 1) \to (m, 1)$ | `Z2 = A1 @ self.W2 + self.b2` |
| Output probability | $A_2 = \sigma(Z_2)$ | $(m, 1)$ | `A2 = sigmoid(Z2)` |

The output layer is exactly logistic regression — applied to $A_1$ instead of $X$. The hidden layer is what gives the model its non-linearity.

### From my code

```python
def forward(self, X):
    Z1 = X @ self.W1 + self.b1
    A1 = np.tanh(Z1)
    Z2 = A1 @ self.W2 + self.b2
    A2 = sigmoid(Z2)
    return A2, {"X": X, "Z1": Z1, "A1": A1, "A2": A2}   # cache for backprop
```

The returned dictionary is the **cache**: backpropagation needs $X$, $A_1$ and $A_2$ from the forward pass (see [Backpropagation](backpropagation.md)).

## 3. Initialization

```python
self.W1 = rng.normal(0, np.sqrt(2 / input_size), (input_size, hidden_size))   # He-style
self.b1 = np.zeros((1, hidden_size))
self.W2 = rng.normal(0, np.sqrt(1 / hidden_size), (hidden_size, 1))           # Xavier-style
self.b2 = np.zeros((1, 1))
```

- **Weights are random, biases are zero.** The scale of the random weights shrinks with layer size so activations start in a reasonable range instead of saturating (the factors $\sqrt{2/n}$ and $\sqrt{1/n}$ are the He and Xavier conventions).
- **Zero weights would be a disaster.** Every hidden unit would compute the same thing and receive the same gradient, so they would stay identical forever: the whole hidden layer would act as one unit. I checked it: with `W1 = W2 = 0` the loss stays at 0.6931 for 5 000 epochs and accuracy is 0.5 — the network cannot learn anything.
- **`random_state`** makes the initialization reproducible (`42` by default; the XOR test uses `7`).

## 4. Training

```python
def train(self, X, y, epochs=2_000):
    for _ in range(epochs):
        probabilities, cache = self.forward(X)                 # forward pass
        loss = self.compute_loss(y, probabilities)             # binary cross-entropy
        self.loss_history.append(loss)
        dZ2 = probabilities - y                                # ─┐
        dW2 = cache["A1"].T @ dZ2 / m                          │  │ backpropagation
        db2 = np.sum(dZ2, axis=0, keepdims=True) / m           │  │ (derived in
        dA1 = dZ2 @ self.W2.T                                  │  │ backpropagation.md)
        dZ1 = dA1 * (1 - cache["A1"] ** 2)                     │  │
        dW1 = cache["X"].T @ dZ1 / m                           │  │
        db1 = np.sum(dZ1, axis=0, keepdims=True) / m           ─┘
        self.W2 -= self.learning_rate * dW2                    # gradient step,
        self.b2 -= self.learning_rate * db2                    # exactly the same
        self.W1 -= self.learning_rate * dW1                    # update rule as
        self.b1 -= self.learning_rate * db1                    # linear regression
    return self.loss_history
```

Same loop as every other model — predict, cost, gradients, update — with the gradients obtained by backpropagation. It is **full-batch**: every epoch uses all examples.

## 5. Results

### XOR (`test_two_layer_network_learns_xor`)

`hidden_size=8`, `learning_rate=0.3`, `random_state=7`, 5 000 epochs.

| | Value |
|---|---|
| Loss, first → last | 0.7268 → 0.0010 |
| Accuracy | 1.000 |
| Probabilities for (0,0), (0,1), (1,0), (1,1) | 0.0003, 0.9991, 0.9987, 0.0014 |

The network solves in 5 000 epochs a problem logistic regression could not touch. Two ablations confirm that both the width and the random init matter:

| Variant | Final loss | Accuracy |
|---|---|---|
| As above (8 hidden units, random init) | 0.0010 | 1.000 |
| 8 hidden units, **zero** init | 0.6931 | 0.500 |
| **1** hidden unit, random init | 0.4787 | 0.750 |

One hidden unit is not enough to build the two features XOR needs; zero init never breaks the symmetry. (The test asserts `>= 0.99` accuracy and that the loss decreased.)

### Handwritten digits 0 vs 1 (`main()`)

Loads scikit-learn's digits dataset, keeps only the 0s and 1s (360 images: 178 zeros, 182 ones, 64 features each), scales the pixels by /16, shuffles with seed 42, splits 80/20 (288 train / 72 test), and trains `hidden_size=32`, `learning_rate=0.1` for 1 500 epochs. This is the **only** place the project touches scikit-learn — and it is for the data, not the model.

```bash
pip install -e ".[digits]"
python -m ml_from_scratch.neural_network
```

| | Value |
|---|---|
| Test accuracy (72 held-out images) | **1.000** |
| Second run, same command | 1.000 — the setup is fully seeded |

Measured in a clean environment (Python 3.13, NumPy 2.5.5, scikit-learn 1.10.0); the demo also plots the training loss. A perfect score here is expected rather than impressive: 0 and 1 are the two most separable digits. What it shows is that the pipeline — load, scale, split, train, backprop, evaluate on held-out data — works end to end, not that the network is general-purpose.

## 6. Hyperparameters

| Hyperparameter | Effect | In my runs |
|---|---|---|
| `hidden_size` | Capacity: how many features the hidden layer can learn | 8 for XOR, 32 for digits |
| `learning_rate` | Step size | 0.3 for XOR, 0.1 for digits |
| `epochs` | Training length | 5 000 / 1 500 |
| `random_state` | Initialization | fixed for reproducibility |

No hyperparameter search is implemented; these values were chosen by hand.

## 7. Limitations

- **Binary only** (one sigmoid output).
- **Full-batch** training; no mini-batches.
- **No regularization, dropout or early stopping** — overfitting is possible with wide networks.
- **No feature scaling inside the model** (the digits loader does its own `/16`).
- **Fixed seed** is a reproducibility feature, not a guarantee: a different seed can converge differently on a non-convex cost.

## Self-check

1. Why can logistic regression not solve XOR even with more iterations?
2. What does the hidden layer of the network learn, conceptually, that makes XOR solvable?
3. Why are the biases initialized to zero but the weights not?
4. Where in `train()` is the gradient descent, and where is the backpropagation?
5. The XOR test trains and evaluates on the same four points. What does the 100 % prove, and what does it not prove?

<details>
<summary>Answers</summary>

1. Its decision boundary is a single straight line, and no line separates the XOR points. More iterations cannot change the model's shape; from zero weights the gradients even cancel exactly, so it does not move at all.
2. New features that are non-linear combinations of the inputs (roughly "both on" and "both off"), in which the four points become linearly separable.
3. Random weights break the symmetry between hidden units; zero biases are fine because the random weights already make the units differ. With zero weights every unit would stay identical.
4. The last four lines (`self.W2 -= ...`) are gradient descent; the seven lines before them (`dZ2 = ...` to `db1 = ...`) are backpropagation.
5. It proves the network *can* represent and learn XOR with this architecture and seed. It does not prove generalization — there are no unseen points, and only four examples.
</details>
