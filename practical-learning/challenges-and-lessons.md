# Challenges and lessons

📝 **Status:** what building `ml-from-scratch` taught me, what is still open, and where I stand.

**Related:** [Experiments](experiments.md) · [Implementation notes](implementation-notes.md) · [Machine learning introduction](../foundations/machine-learning-introduction.md)

---

## 1. My problem-solving process

The same six steps work for a code problem and for an ML algorithm; only the wording changes:

| Step | For an ML algorithm |
|---|---|
| 1. Understand the problem | what does the model predict? what is the cost? what do I already know? |
| 2. Look at the example | run it on a toy dataset (`y = 2x`) whose answer I know in advance |
| 3. Break it into small steps | validate → cost → gradients → update → predict |
| 4. Write the steps in plain language | the formulas (see the math-to-code table in [Implementation notes](implementation-notes.md) §5) |
| 5. Convert into Python | one function per step |
| 6. Test | assert on the known answer (22.0, `w ≈ 2`) |

The step that matters most is step 4. Once the steps are written in plain language or as a formula, the conversion to Python is almost mechanical; the hard part is turning a problem into steps, not the syntax.

## 2. Lessons from building `ml-from-scratch`

These are things the code taught me, each tied to a line that exists because of it.

### 2.1 Write the cost function first

The cost is the compass. The first commit of the project (Sep 30) was "Start linear regression cost function", not "start gradient descent". Once `compute_cost` returned 22.0 on the toy data — a number I could compute by hand — every later step had something to be checked against.

### 2.2 Build in small pieces and test each one

The git history is the lesson: cost function → gradient descent and plot → tests → (later) the other models. Each commit is one idea. A small step that passes its test is worth more than a large step you cannot debug.

### 2.3 Get the loop version working, then vectorize

The first gradient-descent commit computed the gradient as `np.sum((y_pred - y) * X)`; the final code uses `np.dot(errors, X)`. Same quantity, one call. The vectorized form is only trustworthy because the plain form was there first to compare against (see [NumPy](../python-for-ml/numpy.md) §9).

### 2.4 The error is the gradient

For linear regression, logistic regression **and** the output layer of the network, the gradient is built from the same thing: the error $(\hat y - y)$. Once that clicked, the three `gradient_descent` functions stopped looking like three separate formulas.

### 2.5 Exponentials overflow; logarithms of zero explode

`np.exp(710)` is `inf` and `np.log(0)` is `-inf`, and a single such value turns the whole cost into `nan`. The clips in `sigmoid` and `compute_cost` are two lines that prevent two different failures. Lesson: when a cost becomes `nan`, look for an unguarded `exp` or `log` before blaming the learning rate.

### 2.6 Zero-initialized weights freeze a network

With `W1 = W2 = 0`, the XOR network stays at loss 0.6931 and accuracy 0.5 for 5 000 epochs (see [Experiments](experiments.md) §6). Every hidden unit computes the same thing and gets the same gradient, so nothing ever differentiates them. Random initialization is not a detail; it is a requirement.

### 2.7 A linear model cannot learn XOR — and more iterations will not help

Logistic regression on XOR, from zero weights, never moves: every probability is exactly 0.5 after 5 000 iterations because the four gradients cancel. A model whose *shape* is wrong cannot be fixed by training longer. That is the whole argument for hidden layers.

### 2.8 Empty clusters happen

In K-Means a centroid can end up with no members; the mean of nothing is `nan`. Handling it (re-seed at the farthest point) was a small piece of code that prevents a crash on real data.

### 2.9 The learning rate belongs to the data

The same `0.01` converges on `X = [1..5]` and produces `nan` on `X = [1000..5000]`. There is a sharp edge (0.169 for the first dataset) and it moves with the scale of the features (see [Experiments](experiments.md) §2–3). Lesson: scale features, and never carry a learning rate from one dataset to another without checking the cost history.

### 2.10 Evaluate on data the model has not seen

The logistic demo reports 0.833 on its own training data, and even the *true* generating weights only get 0.810 on that sample (see [Experiments](experiments.md) §4b). Training-set numbers measure fit, not skill. The only honest number comes from a held-out split.

### 2.11 Assert on answers you know

Every test in the project checks something derivable independently: 22.0 by hand, `sigmoid(0) = 0.5`, a separable toy set reaching accuracy 1.0. Tests that compare against "whatever it printed last time" would not catch a wrong formula; tests against known values do.

### 2.12 Keep the demos out of the library path

`if __name__ == "__main__": main()`, matplotlib imported inside the plotting function, fixed seeds. The library imports cleanly, the tests run in under a second, and the demos still print the numbers in these notes.

### 2.13 Say what is not done

The README claims no heart-disease accuracy because no dataset and split are bundled, and lists the missing pieces. A reader who knows the limits can trust the rest.

## 3. Open challenges

| Challenge | Why it is open | Where it is described |
|---|---|---|
| Metrics and honest evaluation | no `metrics.py`, only one train/test split | [Model evaluation](../machine-learning/model-evaluation.md) §7 |
| Feature scaling inside the trainers | not implemented; measured consequence is known | [Data preprocessing](../python-for-ml/data-preprocessing.md) §5 |
| A real dataset end to end (heart disease) | needs pandas, encoding, imputation, split — the loader requires a clean numeric CSV | [pandas](../python-for-ml/pandas.md), [Data preprocessing](../python-for-ml/data-preprocessing.md) §11 |
| Multiclass (softmax) | all classifiers are binary | [Activation functions](../deep-learning/activation-functions.md) §6 |
| Mini-batch training | everything is full-batch | [Gradient descent](../machine-learning/gradient-descent.md) §7 |
| Regularization / early stopping | none; the network can memorize | [Model evaluation](../machine-learning/model-evaluation.md) §5 |
| Choosing k without looking | elbow only; no silhouette | [K-Means](../machine-learning/k-means.md) §5 |
| Deeper / autograd-built network | the network's gradients are hand-written; `micrograd.py` is scalar-only | [Automatic differentiation](../deep-learning/automatic-differentiation.md) §7 |

## 4. Where I stand

**I can now:**

- explain and implement half-MSE, binary cross-entropy and inertia, and derive the gradients for linear and logistic regression;
- run and diagnose gradient descent from its cost history, and explain the learning-rate limit for a quadratic cost;
- implement K-Means with K-Means++ and handle empty clusters;
- build a two-layer network, write its backpropagation by hand, and explain why each derivative has the shape it does;
- build a scalar autograd engine and explain reverse-mode differentiation;
- write tests against known answers and read a NumPy error about shapes without panicking.

**I cannot yet:**

- run a real, messy dataset through a proper preprocessing pipeline;
- evaluate a model with anything beyond accuracy and the training cost;
- train a multiclass model or use mini-batches;
- say much about decision trees, SVMs, PCA, or reinforcement learning.

The next items are the first two rows of the open-challenges table: a `metrics.py`, then feature scaling inside the trainers.

## Self-check

1. Which lesson explains why the network uses `rng.normal(...)` for `W1` instead of zeros?
2. Which lesson is the reason `compute_cost` clips probabilities?
3. What is the one-line argument for hidden layers?
4. Name the three quantities that all three gradient-descent implementations share.
5. What are the first two things to build next, and why those first?

<details>
<summary>Answers</summary>

1. Lesson 2.6: zero weights make every hidden unit identical, so they receive identical gradients and the network never learns.
2. Lesson 2.5: a confident wrong prediction can produce a probability of exactly 0 or 1, and `log(0)` makes the whole cost `nan`.
3. A linear decision boundary cannot separate XOR; a hidden layer learns new features in which the problem becomes linearly separable.
4. The error $(\hat y - y)$, the average over $m$, and the update `param -= learning_rate * gradient`.
5. `metrics.py` first, because every later experiment needs an honest number to report; then feature scaling, because the learning-rate experiments show it is a prerequisite for any real dataset.
</details>
