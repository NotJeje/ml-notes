# NumPy

✅ **Status:** used throughout `ml-from-scratch` — every model is NumPy and nothing else.

**Related:** [pandas](pandas.md) · [Data preprocessing](data-preprocessing.md) · [K-Means](../machine-learning/k-means.md) (broadcasting) · [Logistic regression](../machine-learning/logistic-regression.md) (matmul)

**Docs:** [NumPy — the absolute basics for beginners](https://numpy.org/doc/stable/user/absolute_beginners.html) · [Quickstart](https://numpy.org/doc/stable/user/quickstart.html) · [Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html) · [`numpy.matmul`](https://numpy.org/doc/stable/reference/generated/numpy.matmul.html) · [`numpy.random.Generator`](https://numpy.org/doc/stable/reference/random/generator.html)

---

## 1. Why NumPy

A Python list has no shape, no type and no vectorized math: ` [1,2] * 2` gives `[1, 2, 1, 2]`, not `[2, 4]`. A NumPy **array** (`ndarray`) is a typed grid of numbers on which arithmetic acts elementwise, in compiled code:

```python
import numpy as np
X = np.array([1, 2, 3, 4, 5], dtype=float)
w, b = 2.0, 1.0
print(w * X + b)          # [ 3.  5.  7.  9. 11.]
print(X ** 2)             # [ 1.  4.  9. 16. 25.]
```

That one line, `w * X + b`, **is** my linear-regression model. No loop. Every model in the project is a handful of such lines.

## 2. Arrays: shape, dtype, dimensions

```python
A = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])   # 3 examples × 2 features
A.shape        # (3, 2)   rows × columns
A.ndim         # 2         number of dimensions
A.dtype        # float64
m, n = A.shape # m = 3, n = 2  — exactly what logistic regression does
```

**1-D vs 2-D matters in my code.** Linear regression insists on 1-D `X` (one feature), logistic regression on a 2-D `X` (a matrix with one column per feature). Getting it wrong raises:

```python
np.asarray([1, 2, 3]).ndim          # 1
np.asarray([[1], [2], [3]]).ndim    # 2   ← shape (3, 1): three examples, one feature
np.asarray([[1], [2], [3]]).shape   # (3, 1)
```

Creating arrays: `np.array`, `np.arange(1, 6, dtype=float)` → `[1. 2. 3. 4. 5.]`, `np.linspace(0, 1, 5)`, `np.zeros(n)`, `np.ones`, `np.zeros((1, 4))`. Reshaping: `arr.reshape(2, 3)`, `arr.ravel()` (flatten), `arr[:, None]` (add an axis).

## 3. Elementwise arithmetic and reductions

| Operation | Example | Result |
|---|---|---|
| elementwise `+ - * / **` | `X * 2 + 1` | acts on every element |
| `np.sum(a)` | `np.sum([1, 2, 3])` | 6 |
| `np.sum(a, axis=0)` | sum **down** each column | per-column totals |
| `np.sum(a, axis=1)` | sum **across** each row | per-row totals |
| `np.mean(a, axis=0)` | average per column | |
| `np.dot(a, b)` | `np.dot([1, 2, 3], [4, 5, 6])` | 32 — sum of products |
| `np.argmin(a)` | `np.argmin([3, 1, 2])` | 1 — **index** of the smallest |
| `np.argmax` | | index of the largest |

The `axis` rule: `axis=k` removes dimension `k` by combining over it. A $(3, 2)$ array summed over `axis=0` becomes $(2,)$; over `axis=1` becomes $(3,)$.

The cost function is two reductions in one line:

```python
np.sum((predictions - y_array) ** 2) / (2 * X_array.size)      # elementwise error, square, sum, divide
```

## 4. Matrix multiplication with `@`

`@` is matrix multiplication (also `np.dot` for 2-D). Shapes must line up: $(m, n) @ (n, k) \to (m, k)$.

```python
X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])   # (3, 2)
w = np.array([1.0, 1.0])                             # (2,)
X @ w                                                # [ 3.  7. 11.]  shape (3,)
X.T.shape                                            # (2, 3)   transpose
```

Where it appears in my code, with shapes:

| Line | Shapes | Meaning |
|---|---|---|
| `X_array @ weights_array + bias` | $(m, n) @ (n,) \to (m,)$ | a score per example (logistic regression) |
| `X_array.T @ errors` | $(n, m) @ (m,) \to (n,)$ | one gradient per feature |
| `X @ self.W1 + self.b1` | $(m, n_{in}) @ (n_{in}, h) \to (m, h)$ | hidden pre-activations |
| `cache["A1"].T @ dZ2` | $(h, m) @ (m, 1) \to (h, 1)$ | gradient of the output weights |
| `dZ2 @ self.W2.T` | $(m, 1) @ (1, h) \to (m, h)$ | gradient flowing back to the hidden layer |

A useful habit: when a matmul surprises you, write the shapes under it. Nine times out of ten the mismatch is obvious.

## 5. Broadcasting

Broadcasting is how NumPy combines arrays of *different* but compatible shapes by virtually stretching the smaller one. Two rules cover everything in the project:

1. If an array has fewer dimensions, prepend 1s to its shape.
2. Dimensions of size 1 are stretched to match; all other dimensions must be equal.

```python
X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])      # (3, 2)
X + np.array([1.0, 2.0])                                # (2,) → (1, 2) → (3, 2): adds 1 to column 0, 2 to column 1
X + np.array([[10.0, 20.0]])                            # (1, 2) → (3, 2): same thing
```

| In my code | Shapes | What it does |
|---|---|---|
| `X_array @ weights_array + bias` | $(m,) + ()$ | adds the scalar bias to every example |
| `X @ self.W1 + self.b1` | $(m, h) + (1, h)$ | adds each hidden unit's bias to every row |
| `np.sum(dZ2, axis=0, keepdims=True)` | $(m, 1) \to (1, 1)$ | `keepdims` keeps the shape broadcastable for the update |
| `X_array - new_centroids[labels]` | $(m, d) - (m, d)$ | subtracts each point's own centroid (fancy indexing first) |

### The K-Means distance trick

The most intimidating line in the project computes the distance from every point to every centroid at once:

```python
X = np.array([[0.0, 0.0], [1.0, 1.0], [4.0, 4.0]])     # 3 points, 2-D
centroids = np.array([[0.0, 0.0], [3.0, 3.0]])          # 2 centroids

X[:, None, :]            # (3, 1, 2)   each point on its own row of a 3-D grid
centroids[None, :, :]    # (1, 2, 2)   each centroid on its own column

diff = X[:, None, :] - centroids[None, :, :]            # (3, 2, 2)  diff[i, j] = x_i − μ_j
distances = np.sum(diff ** 2, axis=2)                   # (3, 2)     squared distance from point i to centroid j
np.argmin(distances, axis=1)                            # [0 0 1]    nearest centroid per point
```

```text
distances =            nearest centroid
  point 0 → [[ 0. 18.]      [0 0 1]      point 0 → centroid 0 (distance 0)
  point 1 →  [ 2.  8.]                  point 1 → centroid 0 (distance 2)
  point 2 →  [32.  2.]]                 point 2 → centroid 1 (distance 2)
```

It replaces a double `for` loop (over points and centroids) with one vectorized expression. See [K-Means](../machine-learning/k-means.md) §3.

## 6. Indexing and masks

```python
labels = np.array([0, 0, 1])
X[labels == 1]                 # rows where the mask is True  → fancy (boolean) indexing
members = X_array[labels == cluster_id]      # kmeans.py: the members of one cluster
np.isin(digits.target, [0, 1])               # boolean mask: True where target is 0 or 1
X[mask]                                       # keep only those rows
new_centroids[labels]                         # gather: for each point, its centroid's row
distances[np.arange(len(X)), labels]         # pick distances[i, labels[i]] for every i
```

## 7. Randomness

```python
rng = np.random.default_rng(42)      # a local generator; setting the seed makes runs reproducible
rng.normal(size=(400, 2))            # standard normal, shape (400, 2)
rng.normal(loc=(-3, -2), scale=0.6, size=(100, 2))   # a blob
rng.random(400)                      # uniform in [0, 1)
rng.integers(len(X))                 # a random integer in [0, len(X))
rng.choice(len(X), p=probabilities)  # sample an index with the given probabilities (K-Means++)
rng.permutation(len(X))              # a shuffled order of 0..n−1 (train/test split)
```

Every module in the project takes a `random_state` / uses a fixed seed so that the demos and tests are reproducible. Prefer `default_rng` over the legacy `np.random.seed`.

## 8. Utilities used in the project

| Function | Use in the code |
|---|---|
| `np.asarray(x, dtype=float)` | accept lists or arrays, force float — in every validation helper |
| `np.clip(a, lo, hi)` | `np.clip(z, -500, 500)` and `np.clip(p, 1e-15, 1-1e-15)` for numerical stability |
| `np.all(np.isfinite(a))` | reject `nan`/`inf` inputs |
| `np.isin(a, [0, 1])` | check that labels are binary / select digits 0 and 1 |
| `np.linalg.norm(a)` | size of the centroid shift in K-Means |
| `np.exp`, `np.log`, `np.tanh` | sigmoid, cross-entropy, activation |
| `np.stack([...])` | stack per-centroid distance vectors into a matrix in K-Means++ |
| `np.bincount(labels)` | cluster sizes (used in the experiments, not in the library) |
| `np.column_stack([x, ones])` | build the design matrix for the normal equation |
| `np.linalg.lstsq(A, y)` | least squares in one call |
| `np.vstack` | concatenate blobs vertically in the K-Means demo |

## 9. Vectorize, but keep it readable

A first version of the gradient can be written as `np.sum((y_pred - y) * X)`; the final code uses `np.dot(errors, X_array)`. Same thing, one call. The usual progression:

1. Write the loop version so you are sure what is being computed.
2. Replace sums of products with `np.dot` / `@`, elementwise ops stay as they are.
3. Check both give the same number on a tiny input.

Vectorized code is not automatically faster for tiny inputs (five points), but it becomes the only option at thousands of points, and it mirrors the math: `X.T @ errors / m` *looks like* $\frac{1}{m}X^\top(\hat y - y)$.

## Self-check

1. What is the shape of `X.T @ errors` if `X` is $(400, 2)$ and `errors` is $(400,)$?
2. `np.sum(A, axis=0)` on a $(3, 2)$ array returns what shape?
3. Explain `X[:, None, :] - centroids[None, :, :]` in words.
4. Why `np.random.default_rng(42)` instead of `np.random.seed(42)`?
5. What does `keepdims=True` buy you in `np.sum(dZ2, axis=0, keepdims=True)`?

<details>
<summary>Answers</summary>

1. $(2, 3) @ (400,)$ — the transpose of `X` is $(2, 400)$, so the result is $(2,)$: one gradient per feature.
2. $(2,)$: one sum per column.
3. For every point $i$ and every centroid $j$, it forms the difference vector $x_i - \mu_j$, as a $(m, k, d)$ array, so the next step can square and sum over the features.
4. It creates an independent, local generator; the global `seed` mutates global state and is easier to leak between unrelated code. Both are reproducible; `default_rng` is the modern API.
5. It keeps the result at $(1, 1)$ instead of squeezing to `()`, so it still broadcasts cleanly against the $(1, 1)$ bias in the update.
</details>
