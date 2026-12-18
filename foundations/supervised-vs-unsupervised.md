# Supervised vs unsupervised learning

📝 **Status:** foundations — both are implemented in `ml-from-scratch` (linear/logistic regression and the neural network are supervised; K-Means is unsupervised).

**Related:** [Types of machine learning](types-of-machine-learning.md) · [Cost functions](../machine-learning/cost-functions.md) · [K-Means](../machine-learning/k-means.md)

---

## 1. The one difference: labels

A **label** is the correct answer attached to an example. Supervised learning has one for every training example; unsupervised learning has none. Everything else follows from that single fact.

```text
supervised dataset          unsupervised dataset
X  ──►  y                   X  ──►  ?
size, rooms ──► price       size, rooms ──►  (nothing)
pixels      ──► "cat"       pixels      ──►  (nothing)
```

The word "supervised" means the labels supervise the training: every prediction is checked against them.

## 2. Side by side

| | Supervised | Unsupervised |
|---|---|---|
| Data | $(X, y)$ pairs | $X$ only |
| Question answered | "What is $y$ for this new $x$?" | "What structure does $X$ have?" |
| What is minimized | A cost that compares predictions to labels: $\hat y$ vs $y$ | A cost that describes the data itself: distance to cluster centres (inertia) |
| Output of training | A model with parameters ($w, b$, weights) | Centroids, or a transformed representation |
| Can it predict for *new* data? | Yes, that is the whole point | Sometimes (K-Means: assign a new point to the nearest centroid) |
| Evaluation | Compare predictions with held-out labels: accuracy, MSE… | Harder: no ground truth; inertia, silhouette, or eyeballing |
| In my project | `gradient_descent(X, y, …)`, `model.train(X, y, …)` | `kmeans(X, k, …)` |
| Typical uses | Spam detection, price prediction, diagnosis | Segmentation, compression, exploration, anomaly detection |

## 3. The difference is visible in the function signatures

**From my code** — supervised models take the labels as a required argument:

```python
# linear_regression.py
def gradient_descent(X, y, w=0.0, b=0.0, learning_rate=0.01, iterations=1_000):
    ...

# logistic_regression.py
def gradient_descent(X, y, learning_rate=0.1, iterations=1_000):
    ...

# neural_network.py
def train(self, X, y, epochs=2_000):
    ...
```

**From my code** — K-Means has no `y` parameter at all:

```python
# kmeans.py
def kmeans(X, k, max_iterations=300, tolerance=1e-4, random_state=42):
    ...
```

If you ever forget which family an algorithm belongs to, look at what it asks for.

## 4. What "learning" optimizes in each case

**Supervised:** the error $(\hat y - y)$ is the engine. The gradient of the cost is built from it:

```python
errors = (w * X_array + b) - y_array     # needs y
dw = float(np.dot(errors, X_array) / m)
```

**Unsupervised (K-Means):** there is no error, so the algorithm defines its own objective: each point should be close to its centroid. It measures that directly with distances:

```python
distances = np.sum((X_array[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
labels = np.argmin(distances, axis=1)              # assign each point to the nearest centroid
new_centroids[cluster_id] = members.mean(axis=0)   # move each centroid to the mean of its members
```

Assign, then update, then repeat. The quantity that shrinks is **inertia** $\sum_i \lVert x^{(i)} - \mu_{c(i)} \rVert^2$, the total squared distance from every point to its assigned centroid.

| | Supervised | Unsupervised (K-Means) |
|---|---|---|
| Target | $y$ (given) | the centroid of the nearest cluster (computed) |
| "Error" | $\hat y - y$ | $x - \mu_{c}$ |
| Objective | cost $J(w, b)$ | inertia |
| Who improves it | gradient step on parameters | moving centroids to the mean |

## 5. The confusion to avoid: clusters are not classes

K-Means outputs labels `0, 1, 2, …`, which look exactly like classification labels. They are not the same thing:

- A **class** has a meaning defined *before* training: "1 = spam".
- A **cluster** has no meaning: it is just "the group of points nearest centroid #2". Which number a cluster gets depends on random initialization.

So after K-Means, someone still has to look at the clusters and say what they are. And K-Means will happily produce $k$ groups even if the data has no groups at all — it is minimizing inertia, not looking for "real" categories.

## 6. When to use which

Use **supervised** learning when:

- You have labelled examples, or can afford to label some.
- You need to predict a specific thing for new inputs.
- You need to measure performance (you need labels for that).

Use **unsupervised** learning when:

- There are no labels and labelling is expensive.
- You want to *explore* the data before deciding what to predict.
- The structure itself is the product (segmentation, compression, anomaly detection).

Often they are used together: cluster first to understand the data, then train a supervised model on the groups you found.

## 7. What both share

Despite the difference, the two families have the same skeleton:

```text
define an objective  ──►  compute how bad the current answer is  ──►  adjust  ──►  repeat
```

For supervised models the adjustment is a gradient step on parameters; for K-Means it is recomputing centroids. Both stop when the objective stops improving (fixed iterations for gradient descent, a tolerance on centroid movement for K-Means). Both return a **history** list so the convergence can be inspected or plotted — that is a habit, not an accident (see [Implementation notes](../practical-learning/implementation-notes.md)).

## Self-check

1. Which argument in `gradient_descent` makes it a supervised algorithm?
2. K-Means returns `labels`. Why is calling them "predictions" misleading?
3. Name one thing you can compute for a supervised model that you cannot compute for K-Means, and why.
4. A shop has customer records with an "age" column and wants to group customers by spending habits. Supervised or unsupervised? What would make it the other?

<details>
<summary>Answers</summary>

1. `y`, the labels. Without it the error `errors = predictions - y_array` cannot be computed.
2. Because the numbers are arbitrary: they identify which centroid each point is nearest to, not a category with a meaning. Swap the random seed and the numbering can change.
3. Accuracy (or any comparison with the truth). K-Means has no truth to compare against; it can only report inertia.
4. Unsupervised as stated (grouping with no target). It becomes supervised if the shop has, say, a "churned" column and wants to predict it.
</details>
