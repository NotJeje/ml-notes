# Types of machine learning

📝 **Status:** foundations — supervised (linear regression, logistic regression, neural network) and unsupervised (K-Means) are implemented; reinforcement learning is not.

**Related:** [Machine learning introduction](machine-learning-introduction.md) · [Supervised vs unsupervised](supervised-vs-unsupervised.md) · [Regression vs classification](regression-vs-classification.md)

---

## 1. The three families

Machine learning problems are usually sorted by **what kind of feedback the algorithm gets**:

| Family | Feedback available | Goal | Typical algorithms | In my project |
|---|---|---|---|---|
| **Supervised** | Labels $y$ for every example | Predict $y$ for new $x$ | Linear/logistic regression, neural networks, decision trees | Linear regression, logistic regression, two-layer network |
| **Unsupervised** | No labels, only $X$ | Find structure in $X$ | K-Means, PCA, anomaly detection | K-Means |
| **Reinforcement** | Rewards from an environment | Learn a behaviour policy that maximizes reward | Q-learning, policy gradients | — |

The first two cover most of what "machine learning" means in practice, and they are the only two I have implemented, so they get most of the space here.

## 2. Supervised learning

The dataset is a set of **input–output pairs**: $\{(x^{(1)}, y^{(1)}), \dots, (x^{(m)}, y^{(m)})\}$. The algorithm's job is to find a function $f$ such that $f(x) \approx y$, including for $x$ it has never seen.

Two sub-types, named after the output:

- **Regression** — $y$ is a continuous number (price, temperature, age). → [Linear regression](../machine-learning/linear-regression.md)
- **Classification** — $y$ is a category (spam / not spam, digit 0–9, healthy / sick). → [Logistic regression](../machine-learning/logistic-regression.md), [Neural networks](../deep-learning/neural-networks.md)

Andrew Ng's examples: predicting house price from size (regression), recognizing an image among a fixed set of categories (classification), spam filtering (classification).

What every supervised model in the project has in common:

```python
# the same shape every time
model.fit(X, y)        # or gradient_descent(X, y, ...) / model.train(X, y, ...)
model.predict(X_new)
```

The labels are what make the learning loop possible: without $y$, there is no error $(\hat y - y)$, no gradient, no update.

## 3. Unsupervised learning

The dataset is only inputs: $\{x^{(1)}, \dots, x^{(m)}\}$. There is nothing to "predict"; the algorithm is asked to **describe** the data: which points belong together, which directions carry the most variation, which points look unlike the rest.

| Task | Question | Algorithm | In my project |
|---|---|---|---|
| Clustering | Which points form groups? | K-Means | Yes → [K-Means](../machine-learning/k-means.md) |
| Dimensionality reduction | How can I keep the information in fewer features? | PCA | No |
| Anomaly detection | Which points are unlike the rest? | Isolation forest, one-class SVM | No |
| Density estimation | What does the data distribution look like? | GMMs | No |

The signature difference is visible in the code: K-Means takes `X` and `k` and never sees a `y`.

```python
centroids, labels, history = kmeans(X, k=3)   # no labels anywhere
```

## 4. Reinforcement learning

An **agent** takes **actions** in an **environment** and receives **rewards**. It learns a **policy** — a mapping from states to actions — that maximizes total reward over time. Examples: game-playing agents, robotics control, recommendation policies.

It is different from supervised learning because there are no correct answers, only consequences, and the consequences can arrive long after the action. I have not studied or implemented it yet, so these notes stop here.

## 5. Other distinctions you will hear

These are not in the project. I am recording them so the vocabulary does not surprise me later.

| Term | Meaning | Where it shows up |
|---|---|---|
| **Batch vs online learning** | Batch: train once on all the data. Online: update continuously as new data arrives. | All my code is batch (and **full-batch**: every example is used in every update) |
| **Instance-based vs model-based** | Instance-based: memorize examples and compare new ones to them (KNN). Model-based: learn parameters that generalize | Everything in my project is model-based — K-Means too, since it summarizes the data into centroids |
| **Semi-supervised** | A few labels and a lot of unlabeled data | Not covered |
| **Self-supervised** | Labels are generated from the data itself (predict the next word). This is how large language models are pre-trained | Not covered |
| **Transductive vs inductive** | Transductive: only needed on the given dataset (clustering often). Inductive: needed on future unseen data | K-Means can be either: it returns centroids, so it can label new points |

## 6. Deciding which family a problem belongs to

```text
Do I have the correct answer for each example?
│
├── yes ──► supervised ──► is the answer a number? ──► regression
│                                  └── a category? ──► classification
│
├── no, but I want to find groups / structure ──► unsupervised
│
└── no, but there is an environment that gives rewards ──► reinforcement
```

Worked examples:

| Problem | Family | Why |
|---|---|---|
| Predict a house price from size and rooms | Supervised, regression | Number output, labelled examples |
| Decide if a tumour is benign or malignant | Supervised, classification | Category output, labelled examples |
| Group customers by purchasing behaviour with no labels | Unsupervised, clustering | No answers exist |
| Train a program to play chess by winning/losing | Reinforcement | Feedback is a reward at the end |
| Group the same customers *and* you have a "churned / stayed" column | Could be either: use the column → supervised; ignore it → unsupervised | Having labels does not force you to use them |

## 7. How the three families relate in my project

```text
                         ml-from-scratch
                               │
          ┌────────────────────┼─────────────────────┐
          │                    │                     │
     linear_regression   logistic_regression     kmeans
      (supervised,         (supervised,         (unsupervised,
        regression)        classification)      clustering)
          │                    │
          └──────┬─────────────┘
                 │
          neural_network ──► micrograd (the tool used to build the gradients)
```

## Self-check

1. You have 10 000 images with no labels and want to organize them into albums of similar images. Which family?
2. You have 10 000 images labelled cat / dog / other. Which family, and which sub-type?
3. Why can K-Means not use a cost like $(\hat y - y)^2$?
4. Is your `gradient_descent` online or batch? What would you change to make it the other?

<details>
<summary>Answers</summary>

1. Unsupervised (clustering).
2. Supervised, classification (multiclass: three classes).
3. It has no $y$. There is nothing to subtract; it minimizes inertia (distance to the assigned centroid) instead.
4. Batch — every update uses all of `X` and `y` at once (`np.dot(errors, X_array)` sums over the whole dataset). Online learning would update once per example, looping over rows in random order.
</details>
