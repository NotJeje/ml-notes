# Courses

📝 **Status:** one course in progress, several on the list. Status below reflects what my notes and code actually cover, not intentions.

**Related:** [Books and documentation](books-and-documentation.md) · [Useful links](useful-links.md) · [Challenges and lessons](../practical-learning/challenges-and-lessons.md)

---

## 1. Andrew Ng — Machine Learning Specialization (Coursera)

**Link:** <https://www.coursera.org/specializations/machine-learning-introduction>
**Status:** in progress — my notes cover supervised-learning basics and gradient descent (Course 1 material).
**Role:** the spine of these notes. Everything in [Foundations](../foundations/) and [Machine learning](../machine-learning/) was first met here, then implemented in `ml-from-scratch`.

Three courses:

| Course | Topics | My coverage |
|---|---|---|
| 1. Supervised Machine Learning: Regression and Classification | linear regression, cost functions, gradient descent, logistic regression, regularization, evaluation | implemented linear and logistic regression, cost functions, gradient descent; regularization not yet |
| 2. Advanced Learning Algorithms | neural networks, backpropagation, decision trees, advice for ML (bias/variance) | neural network, backpropagation and autograd implemented; decision trees not yet |
| 3. Unsupervised Learning, Recommenders, Reinforcement Learning | clustering, anomaly detection, collaborative filtering, RL | K-Means implemented; the rest not yet |

How I use it: watch → write the formula in plain language → implement in NumPy → write a test with a known answer. The notes pages are the written result of that loop.

## 2. Andrej Karpathy — Neural Networks: Zero to Hero

**Link:** <https://karpathy.ai/zero-to-hero.html> · first video: [The spelled-out intro to neural networks and backpropagation: building micrograd](https://www.youtube.com/watch?v=VMj-3S1tku0)
**Status:** referenced — my `micrograd.py` is an educational exercise inspired by his [micrograd](https://github.com/karpathy/micrograd), as the project README says.
**Role:** the clearest explanation of what backpropagation *is* (reverse-mode autodiff on a graph) that I know of. Watch the first video before [Automatic differentiation](../deep-learning/automatic-differentiation.md).

## 3. 3Blue1Brown — Neural networks series

**Link:** <https://www.3blue1brown.com/topics/neural-networks> · [Gradient descent, how neural networks learn (chapter 2)](https://www.youtube.com/watch?v=IHZwWFHWa-w)
**Status:** supplementary.
**Role:** intuition, not implementation. The gradient-descent chapter is the best picture of a cost surface I have seen; watch it before [Gradient descent](../machine-learning/gradient-descent.md).

## 4. Stanford CS229 — Machine Learning

**Link:** <https://cs229.stanford.edu/>
**Status:** on the list (not started).
**Role:** the mathematical version of the specialization: probability view of regression, GLMs, kernels, learning theory. When I want to know *why* the formulas look the way they do.

## 5. Google — Machine Learning Crash Course

**Link:** <https://developers.google.com/machine-learning/crash-course>
**Status:** supplementary (reference).
**Role:** short written lessons with the same vocabulary as the specialization; useful for [Model evaluation](../machine-learning/model-evaluation.md) (precision/recall) and [Gradient descent](../machine-learning/gradient-descent.md).

## 6. fast.ai — Practical Deep Learning for Coders

**Link:** <https://course.fast.ai/>
**Status:** on the list (not started).
**Role:** the top-down complement: train real models first, theory after. After the from-scratch project, the natural next step is seeing the same ideas at scale.

## 7. StatQuest (Josh Starmer)

**Link:** <https://www.statquest.com/>
**Status:** supplementary.
**Role:** one concept per video, slowly. Good for anything in [Machine learning](../machine-learning/) that did not click the first time.

## How the courses map onto these notes

| Note | Primary source | Reinforcement |
|---|---|---|
| [Machine learning introduction](../foundations/machine-learning-introduction.md) | Ng, course 1 | — |
| [Types of machine learning](../foundations/types-of-machine-learning.md) | Ng, course 1 | — |
| [Linear regression](../machine-learning/linear-regression.md), [Cost functions](../machine-learning/cost-functions.md), [Gradient descent](../machine-learning/gradient-descent.md) | Ng, course 1 | 3Blue1Brown, Google crash course |
| [Logistic regression](../machine-learning/logistic-regression.md) | Ng, course 1 | StatQuest |
| [Model evaluation](../machine-learning/model-evaluation.md) | Ng, courses 1–2 | Google crash course |
| [K-Means](../machine-learning/k-means.md) | Ng, course 3 | StatQuest |
| [Neural networks](../deep-learning/neural-networks.md), [Backpropagation](../deep-learning/backpropagation.md) | Ng, course 2 | Karpathy, 3Blue1Brown |
| [Automatic differentiation](../deep-learning/automatic-differentiation.md) | Karpathy | — |
| [NumPy](../python-for-ml/numpy.md), [pandas](../python-for-ml/pandas.md) | documentation | — |
