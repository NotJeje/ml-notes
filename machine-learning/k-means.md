# K-Means

✅ **Status:** implemented in `ml-from-scratch` — `kmeans.py`, with tests.

**Related:** [Supervised vs unsupervised](../foundations/supervised-vs-unsupervised.md) · [Cost functions](cost-functions.md) · [Model evaluation](model-evaluation.md) · [NumPy](../python-for-ml/numpy.md) (broadcasting, the distance trick)

**Source:** [kmeans.py](https://github.com/NotJeje/ml-from-scratch/blob/main/src/ml_from_scratch/kmeans.py) · [tests](https://github.com/NotJeje/ml-from-scratch/blob/main/tests/test_kmeans.py)

---

## 1. The problem

You have points and no labels. You believe they fall into $k$ groups. K-Means finds $k$ centroids and tells you which group each point belongs to.

Typical uses: customer segmentation, grouping documents, image compression (replace every pixel by one of $k$ colours), preparing data before a supervised step.

## 2. The algorithm

1. **Choose $k$** — the number of clusters (given by me, not learned).
2. **Initialize $k$ centroids** — pick $k$ points from the data.
3. **Assignment step** — assign every point to its nearest centroid.
4. **Update step** — move each centroid to the mean of the points assigned to it.
5. **Repeat 3–4** until the centroids stop moving.

```text
   iteration 1                iteration 2                iteration 3
   •  •    ¤                 •  •                       •  •
  •••     ¤¤      ──►       ¤•••   ¤     ──►       ¤•••   ¤     (converged)
     ¤        ••    assign     ¤    •••    update     ¤    •••
   move ¤ to the mean of its points ... until nothing moves
```

Each full iteration can only lower (or keep) the inertia, so the process converges. It is the same "repeat until the objective stops improving" shape as gradient descent — just with centroid moves instead of gradient steps.

## 3. My implementation

### Initialization: K-Means++

Picking the first centroids purely at random can land two of them in the same dense blob and leave another blob empty. **K-Means++** spreads them out:

- First centroid: uniformly random.
- Each next centroid: sampled with probability **proportional to the squared distance** to the nearest centroid already chosen. Far-away points are more likely to be picked.

```python
def _initialize_centroids(X, k, rng):
    centroids = [X[rng.integers(len(X))]]
    for _ in range(1, k):
        distances = np.min(np.stack([np.sum((X - center) ** 2, axis=1) for center in centroids]), axis=0)
        total = distances.sum()
        candidate = X[rng.integers(len(X))] if total == 0 else X[rng.choice(len(X), p=distances / total)
        centroids.append(candidate)
    return np.asarray(centroids, dtype=float)
```

### The main loop

```python
for _ in range(max_iterations):
    distances = np.sum((X_array[:, None, :] - centroids[None, :, :]) ** 2, axis=2)   # (m, k)
    labels = np.argmin(distances, axis=1)                                           # assignment
    new_centroids = centroids.copy()
    for cluster_id in range(k):
        members = X_array[labels == cluster_id]
        if len(members):
            new_centroids[cluster_id] = members.mean(axis=0)                        # update: mean of members
        else:
            assigned_distances = distances[np.arange(len(X_array)), labels]
            new_centroids[cluster_id] = X_array[np.argmax(assigned_distances)]      # re-seed an empty cluster
    updated_distances = np.sum((X_array - new_centroids[labels]) ** 2, axis=1)
    history.append(float(updated_distances.sum()))                                  # inertia
    shift = np.linalg.norm(new_centroids - centroids)
    centroids = new_centroids
    if shift <= tolerance:                                                          # converged
        break
```

Four details worth understanding:

| Detail | What it does | Why |
|---|---|---|
| `X[:, None, :] - centroids[None, :, :]` | Builds an $(m, k, d)$ array of differences, then sums over `axis=2` → an $(m, k)$ distance matrix | Every point against every centroid in one vectorized step, no loops (see [NumPy](../python-for-ml/numpy.md) §7) |
| `labels == cluster_id` | Boolean mask selecting the members of one cluster | `members.mean(axis=0)` is the new centroid |
| Empty-cluster branch | If a cluster lost all its points, re-seed it at the point currently **farthest** from its centroid | Otherwise the centroid would be `nan` (mean of nothing) and the cluster would stay empty forever |
| `tolerance` | Stop when the centroids move less than `1e-4` in total | Saves iterations once converged |

### Return value

```python
return centroids, labels.astype(int), history
```

Centroids (shape $(k, d)$), a label per point (shape $(m,)$), and the inertia after each iteration.

## 4. Result on the demo data

`main()` builds three blobs of 100 points each, centred at $(-3, -2)$, $(0, 3)$, $(3, -1)$ with spread 0.6, and runs `kmeans(X, k=3)` (seed 42).

| | Value |
|---|---|
| Iterations until convergence | 2 |
| Inertia | 179.45 |
| Cluster sizes | 100 / 100 / 100 |

| True centre | Learned centroid |
|---|---|
| (−3, −2) | (−3.09, −2.07) |
| (0, 3) | (−0.05, 2.95) |
| (3, −1) | (3.02, −1.24) |

The centroids are the sample means of each blob, so they sit near the true centres but not exactly on them (100 random points per blob). Every point was assigned to the blob it came from.

**Initialization robustness:** running the same data with seeds 0–4 gives inertia 179.449 every time. K-Means++ plus well-separated blobs makes the result essentially independent of the seed. That is not a property of K-Means in general — with overlapping clusters or plain random init, the result would vary.

## 5. Choosing k: the elbow

Inertia always falls as $k$ grows (with $k = m$ every point is its own centroid and inertia is 0), so "lowest inertia" is not a rule. Instead, plot inertia against $k$ and look for the **elbow** — the point where adding another cluster stops helping.

Same data, different $k$:

| $k$ | Final inertia | Drop from previous |
|---|---|---|
| 2 | 1 527.8 | — |
| 3 | 179.4 | −1 348 |
| 4 | 157.7 | −22 |
| 5 | 141.1 | −17 |

From 2 to 3 the inertia collapses by a factor of 8.5; from 3 to 4 it barely moves. The elbow is at 3, which is the true number of blobs.

```text
 inertia
 1500 ┤●
      │ ╲
      │  ╲
      │   ╲
  200 ┤    ●  ← elbow: k = 3
      │     ●●
    0 ┤
      └──┬──┬──┬──┬──
         2  3  4  5   k
```

The elbow method is a visual judgement, not an algorithm. Other options (not implemented): the silhouette score, the gap statistic, or simply choosing $k$ for the application.

## 6. Tests

| Test | What it checks |
|---|---|
| `test_kmeans_finds_two_separated_groups` | Two pairs of nearby points, $k = 2$: two centroids of shape (2, 2), both labels used, inertia did not increase |
| `test_kmeans_rejects_invalid_k` | `k` larger than the number of points raises `ValueError` |

## 7. Limitations

- **$k$ must be chosen in advance.**
- **Assumes round, similarly sized clusters.** Elongated or nested shapes get cut wrongly.
- **Scale-sensitive.** A feature in the thousands dominates one in the tenths; K-Means has no built-in scaling.
- **Local minima.** Depends on initialization (mitigated by K-Means++, not eliminated).
- **Hard assignments.** Every point belongs to exactly one cluster; no "70 % A, 30 % B".
- **Distance metric is fixed** to squared Euclidean.

## 8. What K-Means is not

It is not a classifier. The labels are cluster numbers without meaning, and `kmeans()` never sees a `y`. See [Supervised vs unsupervised](../foundations/supervised-vs-unsupervised.md) §5.

## Self-check

1. Why does each iteration of K-Means never increase the inertia?
2. What problem does K-Means++ solve compared with purely random initialization?
3. Why can an empty cluster appear, and what does my code do about it?
4. Why is "pick the $k$ with the lowest inertia" a bad rule?
5. A dataset has one feature in grams (thousands) and one in metres (tenths). What will K-Means effectively cluster on?

<details>
<summary>Answers</summary>

1. Two reasons: assigning each point to its nearest centroid can only lower that point's distance, and the mean is the point that minimizes the sum of squared distances to the members. Neither step can increase the total.
2. Random init can place several centroids in the same dense region, leaving a real cluster without any centroid and ending in a poor local minimum. K-Means++ spreads the seeds by sampling proportional to squared distance.
3. When no point is nearest to a centroid during the assignment step. The code re-seeds that centroid at the point farthest from its current centroid, which gives the cluster a second chance.
4. Because inertia decreases monotonically with $k$ all the way to 0 at $k = m$. Use the elbow or another criterion.
5. Almost entirely on the gram feature: Euclidean distance is dominated by the feature with the largest numeric range. Standardize the features first.
</details>
