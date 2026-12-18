# ML Notes

My structured notes for learning machine learning: the theory, the math, and the code that goes with it.

The notes are paired with my companion repository **[ml-from-scratch](https://github.com/NotJeje/ml-from-scratch)**, where I implement every algorithm in Python and NumPy instead of calling a ready-made estimator. Each concept page links to the exact code that implements it, so the math and the implementation never drift apart.

> The two old dated journal files (Sep 28 and Oct 4, 2026) were folded into this structure. Nothing was deleted: the machine-learning parts moved into their topic pages, and the journal entries themselves live in [Challenges and lessons](practical-learning/challenges-and-lessons.md).

## Table of contents

### Foundations — the vocabulary and the big picture

| Note | What it answers |
|---|---|
| [Machine learning introduction](foundations/machine-learning-introduction.md) | What is ML, how does it differ from ordinary programming, what does "learning" actually mean? |
| [Types of machine learning](foundations/types-of-machine-learning.md) | Supervised, unsupervised, reinforcement: what are the three families and what belongs to each? |
| [Supervised vs unsupervised](foundations/supervised-vs-unsupervised.md) | The one difference (labels) and how it changes everything downstream |
| [Regression vs classification](foundations/regression-vs-classification.md) | Predicting a number vs predicting a category |

### Machine learning — the classical algorithms

| Note | Implementation |
|---|---|
| [Linear regression](machine-learning/linear-regression.md) | `linear_regression.py` — half-MSE cost, batch gradient descent |
| [Logistic regression](machine-learning/logistic-regression.md) | `logistic_regression.py` — sigmoid, binary cross-entropy, multi-feature |
| [Gradient descent](machine-learning/gradient-descent.md) | The optimizer shared by every model above; learning-rate experiments |
| [Cost functions](machine-learning/cost-functions.md) | Half-MSE, binary cross-entropy, inertia, and what makes a good cost |
| [K-Means](machine-learning/k-means.md) | `kmeans.py` — K-Means++ init, empty-cluster handling, inertia |
| [Model evaluation](machine-learning/model-evaluation.md) | Train/test split, MSE/RMSE/MAE/R², accuracy/precision/recall, overfitting |

### Deep learning — neural networks

| Note | Implementation |
|---|---|
| [Neural networks](deep-learning/neural-networks.md) | `neural_network.py` — two-layer network, tanh + sigmoid, XOR and digits 0 vs 1 |
| [Activation functions](deep-learning/activation-functions.md) | Sigmoid, tanh, ReLU; where each lives in my code |
| [Loss functions](deep-learning/loss-functions.md) | Binary cross-entropy in depth, the `(p − y)` gradient, numerical stability |
| [Backpropagation](deep-learning/backpropagation.md) | The chain rule, layer by layer, mapped to the lines in `train()` |
| [Automatic differentiation](deep-learning/automatic-differentiation.md) | `micrograd.py` — a tiny scalar autograd engine |

### Python for ML

| Note | Status |
|---|---|
| [NumPy](python-for-ml/numpy.md) | Used throughout the project |
| [pandas](python-for-ml/pandas.md) | Notes only — not used in the project yet |
| [Data preprocessing](python-for-ml/data-preprocessing.md) | Mostly not implemented yet; see what exists and why the rest matters |

### Practical learning

| Note | What it is |
|---|---|
| [Experiments](practical-learning/experiments.md) | Lab notebook: every number in these notes, with the setup that produced it |
| [Implementation notes](practical-learning/implementation-notes.md) | Why the code is structured the way it is: layout, validation, tooling, tests |
| [Challenges and lessons](practical-learning/challenges-and-lessons.md) | The old journal entries, my problem-solving process, and what building this taught me |

### Resources

| Note | What it is |
|---|---|
| [Courses](resources/courses.md) | What I'm following and what each one covers |
| [Books and documentation](resources/books-and-documentation.md) | Official docs for every tool in the project, plus books on the list |
| [Useful links](resources/useful-links.md) | Glossaries, datasets, calculators, and other pages worth keeping |

## Suggested reading order

If you are starting from zero, read in this order:

1. [Machine learning introduction](foundations/machine-learning-introduction.md) → [Types of ML](foundations/types-of-machine-learning.md) → [Regression vs classification](foundations/regression-vs-classification.md)
2. [Cost functions](machine-learning/cost-functions.md) → [Gradient descent](machine-learning/gradient-descent.md) → [Linear regression](machine-learning/linear-regression.md)
3. [Model evaluation](machine-learning/model-evaluation.md) → [Logistic regression](machine-learning/logistic-regression.md) → [K-Means](machine-learning/k-means.md)
4. [Activation functions](deep-learning/activation-functions.md) → [Loss functions](deep-learning/loss-functions.md) → [Neural networks](deep-learning/neural-networks.md) → [Backpropagation](deep-learning/backpropagation.md) → [Automatic differentiation](deep-learning/automatic-differentiation.md)
5. [NumPy](python-for-ml/numpy.md) → [Data preprocessing](python-for-ml/data-preprocessing.md) → [pandas](python-for-ml/pandas.md)
6. [Experiments](practical-learning/experiments.md) and [Implementation notes](practical-learning/implementation-notes.md) alongside the code

## Status legend

Every note starts with one of these lines:

| Marker | Meaning |
|---|---|
| ✅ **Implemented** | The algorithm is in `ml-from-scratch`, with tests |
| 📝 **Notes only** | Studied and written down, but not implemented (or not needed) in the project yet |
| 🚧 **Partially implemented** | Some of it exists in the project, the rest is still to do |

Every note ends with a short **self-check** so I can test myself later instead of re-reading.

## Conventions

- Math is written in LaTeX (`$...$` inline, `$$...$$` display), which GitHub renders.
- Code is Python with NumPy. Snippets labelled **From my code** are copied from (or lightly trimmed from) `ml-from-scratch`; the link under each one points at the source.
- Numbers in tables are real outputs of the code on the stated setup. The setups are recorded in [Experiments](practical-learning/experiments.md) so every number can be reproduced.
- $m$ is the number of training examples, $\mathbf{x}$ a feature vector, $y$ the true value, $\hat{y}$ the prediction, $w$ and $b$ the parameters a model learns.

## Timeline

| Date | What happened |
|---|---|
| Sep 28, 2026 | First notes: Andrew Ng's Machine Learning Specialization, supervised learning basics |
| Sep 29–30, 2026 | `ml-from-scratch` repo created; linear-regression cost function started |
| Oct 2, 2026 | Gradient descent and convergence plot added |
| Oct 4, 2026 | Regression math notes: model, cost, gradient descent, connection to code |
| Oct 6, 2026 | Linear regression completed with tests |
| Dec 18, 2026 | Repository finalized: logistic regression, K-Means, two-layer neural network, autograd engine, CI. Notes restructured into this layout |

## Companion project

Everything implemented lives in **[ml-from-scratch](https://github.com/NotJeje/ml-from-scratch)**:

| Component | What is implemented |
|---|---|
| Linear regression | Half-MSE cost, batch gradient descent, prediction, convergence plot |
| Logistic regression | Sigmoid, binary cross-entropy, gradient descent, probability and class prediction, CSV loader |
| K-Means | K-Means++ initialization, assignment/update steps, empty-cluster handling, inertia |
| Two-layer neural network | Forward pass, tanh hidden activation, sigmoid output, backpropagation |
| Tiny autograd engine | Scalar computation graph and reverse-mode autodiff |

Scikit-learn is used only as an optional source for the built-in handwritten-digits dataset, never to train anything.

```bash
git clone https://github.com/NotJeje/ml-from-scratch.git
cd ml-from-scratch
python -m venv .venv && .venv\Scripts\Activate.ps1   # Windows
pip install -e ".[dev]"
python -m pytest -v
python -m ml_from_scratch.linear_regression
```
