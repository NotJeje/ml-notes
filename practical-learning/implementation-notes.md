# Implementation notes

✅ **Status:** describes the code in `ml-from-scratch` as of commit `41bb56e` (Dec 18, 2026).

**Related:** [Experiments](experiments.md) · [Challenges and lessons](challenges-and-lessons.md) · [NumPy](../python-for-ml/numpy.md)

---

## 1. Project layout

```text
ml-from-scratch/
├── .github/workflows/tests.yml      pytest + ruff on every push and PR
├── src/ml_from_scratch/             ← a "src layout": the package lives under src/
│   ├── __init__.py                  one line: __version__ = "1.0.0"
│   ├── linear_regression.py
│   ├── logistic_regression.py
│   ├── kmeans.py
│   ├── neural_network.py
│   └── micrograd.py
├── tests/                           one test file per module
├── pyproject.toml                   metadata, dependencies, pytest + ruff config
├── requirements.txt
├── .gitignore
├── LICENSE                          MIT
└── README.md
```

Why a **src layout**: the package is not importable from the repository root by accident. You have to install it (`pip install -e .`) or set `PYTHONPATH=src`. That guarantees the tests run against the *installed* package, the same thing a user gets, not against whatever happens to be in the current directory.

```toml
[project]
dependencies = ["numpy>=1.24", "matplotlib>=3.7"]
[project.optional-dependencies]
dev = ["pytest>=8", "ruff>=0.6"]      # pip install -e ".[dev]"
digits = ["scikit-learn>=1.3"]        # pip install -e ".[digits]"  (dataset only)

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["src"]                  # pytest can find the package without installing
```

Two dependencies only, and the optional one is for a dataset. Nothing in the project trains with scikit-learn.

## 2. One module per algorithm, same shape

Every module follows the same skeleton, which is what makes them readable side by side:

| Part | Purpose |
|---|---|
| module docstring | one line saying what it is |
| `from __future__ import annotations` + `NDArray` type alias | readable type hints |
| `_validate_xy / _validate_data / _validate_X` | refuse bad input *before* any math |
| `sigmoid` / `compute_cost` | the pieces you can unit-test on their own |
| `gradient_descent(...)` / `kmeans(...)` / a `Model` class | training; returns `(parameters, history)` |
| `predict(...)` / `predict_proba(...)` | inference, no training code |
| `main()` under `if __name__ == "__main__":` | a reproducible demo with a fixed seed |

No module imports another (except through NumPy), so each can be read in isolation.

## 3. Validation helpers

Bad input should fail loudly and early, with a message that says what is wrong. Each module has a private helper:

| Check | Linear | Logistic / NN | K-Means | Error raised |
|---|---|---|---|---|
| `X` 1-D (linear) / 2-D (others) | ✓ | ✓ | ✓ | `ValueError` |
| non-empty, matching lengths | ✓ | ✓ | ✓ | `ValueError` |
| only finite values | ✓ | ✓ | ✓ | `ValueError` |
| labels ∈ {0, 1} | — | ✓ | — | `ValueError` |
| `learning_rate > 0`, `iterations > 0` | ✓ | ✓ | — | `ValueError` |
| `1 <= k <= m`, `max_iterations > 0`, `tolerance >= 0` | — | — | ✓ | `ValueError` |
| `weights.shape == (n,)` | — | ✓ | — | `ValueError` |
| `0 < threshold < 1` | — | ✓ | — | `ValueError` |

```python
def _validate_xy(X, y):
    X_array = np.asarray(X, dtype=float)
    y_array = np.asarray(y, dtype=float)
    if X_array.ndim != 1 or y_array.ndim != 1:
        raise ValueError("X and y must be one-dimensional arrays.")
    ...
    return X_array, y_array
```

The helpers also **normalize**: `np.asarray(..., dtype=float)` means a list of ints is accepted and returned as a float array. Validation returns the cleaned arrays, so the caller never uses the raw input again.

## 4. API decisions

| Decision | Why |
|---|---|
| `gradient_descent` returns `(w, b, costs)` — parameters **and** the cost history | The history is the main diagnostic: plot it, assert it decreases. Costs are recorded **after** each update, so `costs[0]` is not the initial cost |
| `predict_proba` is separate from `predict(threshold=0.5)` | Probabilities are the model's real output; the threshold is a decision applied afterwards (see [Model evaluation](../machine-learning/model-evaluation.md)) |
| Plain functions for linear/logistic, a class for the network | Two parameters fit in a tuple; four weight matrices plus a cache are a stateful object. `train()` returns the loss history and stores parameters on `self` |
| `random_state` parameters with a default (42) | Reproducible by default, overridable |
| K-Means returns `(centroids, labels, history)` | Centroids let you label new points later, not just the training data |
| Trainers take `X, y` as **positional** required arguments and everything else as keyword arguments with defaults | The data is mandatory; every knob has a sensible default |

## 5. The math-to-code mapping

The most useful habit while building this: write the formula, then write the line that *is* the formula.

| Formula | Line |
|---|---|
| $\hat y = wx + b$ | `predictions = w * X_array + b` |
| $J = \frac{1}{2m}\sum(\hat y - y)^2$ | `np.sum((predictions - y_array) ** 2) / (2 * X_array.size)` |
| $\frac{\partial J}{\partial w} = \frac1m\sum(\hat y - y)x$ | `dw = float(np.dot(errors, X_array) / m)` |
| $\hat p = \sigma(Xw + b)$ | `probabilities = sigmoid(X_array @ weights + bias)` |
| $\nabla_w J = \frac1m X^\top(\hat p - y)$ | `dw = (X_array.T @ errors) / m` |
| $-\frac1m\sum[y\log p + (1-y)\log(1-p)]$ | `-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))` |
| $dW_2 = \frac1m A_1^\top dZ_2$ | `dW2 = cache["A1"].T @ dZ2 / m` |
| $dZ_1 = dA_1 \odot (1 - A_1^2)$ | `dZ1 = dA1 * (1 - cache["A1"] ** 2)` |
| inertia $= \sum_i \lVert x_i - \mu_{c(i)}\rVert^2$ | `np.sum((X_array - new_centroids[labels]) ** 2)` |
| $\tanh'(a) = 1 - t^2$ | `self.grad += (1 - t**2) * out.grad` |

If a line cannot be read as its formula in one glance, it is probably doing too much.

## 6. Numerical-stability decisions

| Where | What | Why |
|---|---|---|
| `sigmoid` (both modules) | `np.clip(z, -500, 500)` | `np.exp(710)` overflows to `inf`; the clip keeps the exponential finite while the sigmoid is already indistinguishable from 0 or 1 at ±500 |
| `compute_cost` / `compute_loss` | `np.clip(p, 1e-15, 1 - 1e-15)` | a perfectly confident wrong prediction gives `log(0) = -inf` and a `nan` cost; the clip caps the per-example loss at ≈ 34.5 |
| `K-Means++` | `if total == 0: candidate = X[rng.integers(len(X))]` | if every point is already on a centroid, the probability vector is all zeros — fall back to uniform |
| `kmeans` update | re-seed empty clusters at the farthest point | the mean of zero members is `nan` |
| NN init | `rng.normal(0, sqrt(2 / n_in))`, `sqrt(1 / h)`; biases zero | random weights break symmetry; scaled std avoids saturated first activations |
| `float(...)` around NumPy results | `return float(np.sum(...))` | returns a Python float, not a 0-d array — prints and compares cleanly |

## 7. Randomness and reproducibility

| Where | Seed | What it controls |
|---|---|---|
| `logistic_regression.main` | `default_rng(42)` | the synthetic data |
| `kmeans(..., random_state=42)` default | `default_rng(random_state)` | K-Means++ initialization |
| `kmeans.main` | `default_rng(7)` for the blobs, default 42 for the fit | data; init |
| `TwoLayerNeuralNetwork(random_state=42)` default | `default_rng(random_state)` | weight init |
| `neural_network.main` | `default_rng(42)` | the train/test permutation |
| `test_neural_network` | `random_state=7` | init on XOR |
| `test_kmeans` | `random_state=3` | init |
| linear regression | — | deterministic: no randomness anywhere |

A fixed seed makes a demo reproducible; it does **not** make a result typical. For a non-convex model (the network, K-Means) a different seed can land elsewhere.

## 8. Demos

Every module ends with:

```python
def main() -> None:
    """Run a small reproducible ... demonstration."""
    ...
if __name__ == "__main__":
    main()
```

Run with `python -m ml_from_scratch.linear_regression`. Design choices:

- **Fixed seeds** so the printed numbers are the ones in the notes.
- **Matplotlib is imported inside the plotting functions**, not at module top. The library (cost, gradients, training) therefore has no plotting dependency at import time; tests never touch matplotlib.
- **Print the key numbers** (`w`, `b`, initial/final cost, accuracy, inertia) so a run is informative even with the plot closed.
- The network demo needs the optional `digits` extra and says so in the error message if scikit-learn is missing.

## 9. Tests

Eleven tests, one file per module. They are small, fast (0.76 s), and each one checks a *known* answer:

| Test | Assertion | Why this assertion |
|---|---|---|
| `test_compute_cost_initial` | `compute_cost(X, y, 0, 0) == 22.0` | 22 is derivable by hand; catches any error in the cost formula |
| `test_gradient_descent_reduces_cost_and_learns_line` | `history[-1] < history[0]`, `w ≈ 2 ± 0.03`, `b ≈ 0 ± 0.1` after 2 000 iters | learning actually learns the known line |
| `test_predict` | `predict([2, 3], 2, 1) == [5, 7]` | inference is a plain line |
| `test_rejects_mismatched_data` | `ValueError` | validation |
| `test_sigmoid_midpoint` | `sigmoid([0]) == 0.5` | the one value everyone knows |
| `test_logistic_training_learns_separable_data` | final loss < initial, accuracy == 1.0 | a trivially separable problem must be solved perfectly |
| `test_kmeans_finds_two_separated_groups` | shapes, both labels used, inertia non-increasing | the basic contract |
| `test_kmeans_rejects_invalid_k` | `ValueError` | validation |
| `test_two_layer_network_learns_xor` | loss decreased, accuracy ≥ 0.99 | XOR is the canonical "needs a hidden layer" problem |
| `test_addition_and_multiplication_gradients` | `c == 8`, `a.grad == 4`, `b.grad == 2` | hand-checkable chain rule with a reused variable |
| `test_tanh_gradient` | `x.grad == 1 - tanh(0.5)**2` | closed form known |

Pattern: **assert on cases where the answer is known exactly or to a tolerance you can justify.** No snapshots of past output.

## 10. Tooling

| Tool | Config | Purpose |
|---|---|---|
| pytest | `testpaths = ["tests"]`, `pythonpath = ["src"]`, `addopts = "-ra"` | tests run from the repo root without installing |
| ruff | `line-length = 88`, `target py310`, rules `E, F, I, B, UP` | pycodestyle errors, pyflakes, import sorting, bugbear, pyupgrade |
| GitHub Actions | `tests.yml`: Python 3.12, `pip install -e ".[dev]"`, `pytest -v`, `ruff check .` | the same two checks on every push and PR |

```toml
[tool.ruff.lint]
select = ["E", "F", "I", "B", "UP"]
```

Locally the suite reports `11 passed in 0.76s` (Python 3.13, NumPy 2.5).

## 11. How the code evolved (from the git history)

The repository was built in small, committed steps rather than in one drop:

| Date | Commit | Step |
|---|---|---|
| Sep 30 | `d4262a6` | Start linear regression cost function |
| Oct 2 | `3f20ec1` | Add gradient descent and convergence plot |
| Oct 6 | `7fba384` | Complete linear regression with tests |
| Dec 18 | `42808ba`, `9ab5d01`, `41bb56e` | Build the rest (logistic, K-Means, network, autograd, CI); fix README; finalize |

The Oct 4 notes already show the loop version of the gradient:

```python
dw = (1 / m) * np.sum((y_pred - y) * X)      # Oct 4 notes
dw = float(np.dot(errors, X_array) / m)     # final code — same quantity, vectorized
```

and the synthetic result in those notes ($w \approx 1.974$, $b \approx 0.095$ after 1 000 iterations at lr 0.01) is what `main()` prints today (`1.9738`, `0.0948`, rounded).

## 12. README honesty

The README makes a point of not overclaiming:

- "Scikit-learn is only an optional source for the built-in handwritten-digits dataset; it is not used to train the neural network."
- "The repository intentionally does not claim a heart-disease accuracy number because no particular dataset file and split are bundled."
- A **Limitations** section listing univariate linear regression, binary-only classifiers, no scaling / imputation / hyperparameter search / validation pipeline.

That is the right default for a learning project: say what is implemented, what is measured, and what is not.

## 13. What I would change next

In rough order of value:

1. **`metrics.py`** — accuracy, confusion matrix, precision/recall/F1, MSE/RMSE/MAE/R², a `train_test_split` helper. Small, and it makes every demo an honest evaluation.
2. **Feature scaling** inside the trainers (standardize on the training data, invert for predictions) — the measured reason is in [Experiments](experiments.md) §3.
3. **Multiclass** — softmax output + categorical cross-entropy for the network; one-vs-rest for logistic regression.
4. **Mini-batch** option in `train()`.
5. **Early stopping / regularization** (L2, dropout).
6. **Pandas-based loader** with `na_values`, one-hot encoding, imputation (see [Data preprocessing](../python-for-ml/data-preprocessing.md)).
7. Cross-validation and silhouette for K-Means.

## Self-check

1. Why is the package under `src/`?
2. Why is `costs[0]` not the initial cost? How do the tests get around it?
3. Why are `predict_proba` and `predict` separate functions?
4. Why import matplotlib inside the plotting function instead of at the top of the module?
5. What makes a good unit-test assertion for a learning algorithm?

<details>
<summary>Answers</summary>

1. A src layout makes the package importable only through installation (or `PYTHONPATH`), so tests exercise the installed package rather than whatever is in the working directory.
2. Because the cost is appended after the first parameter update. The tests call `compute_cost(X, y, 0, 0)` directly to get the initial value.
3. Probabilities are the model's output; the class comes from thresholding them. Separating the two lets the threshold be chosen later (on a validation set) without retraining.
4. So that the core library has no matplotlib dependency at import time; tests and headless use never need it.
5. An assertion whose expected value is known independently: by hand (22.0, sigmoid(0) = 0.5), by construction (a perfectly separable toy set → accuracy 1.0), or by a closed form ($1 - \tanh^2$).
</details>
