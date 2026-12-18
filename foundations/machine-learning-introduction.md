# Machine learning introduction

📝 **Status:** foundations — the vocabulary on this page is used by every implemented model in `ml-from-scratch`.

**Related:** [Types of machine learning](types-of-machine-learning.md) · [Regression vs classification](regression-vs-classification.md) · [Linear regression](../machine-learning/linear-regression.md)

---

## 1. What machine learning is

Two definitions worth remembering:

- **Arthur Samuel (1959):** the field of study that gives computers the ability to learn without being explicitly programmed.
- **Tom Mitchell (1997):** a computer program is said to learn from **experience E** with respect to some class of **tasks T** and **performance measure P**, if its performance at T, as measured by P, improves with E.

Mitchell's version is the useful one because it forces you to name the three pieces. For my linear-regression demo:

| Piece | In the demo |
|---|---|
| Task T | Predict $y$ from $x$ with $y = wx + b$ |
| Performance P | The cost $J(w, b)$ (lower is better) |
| Experience E | The five examples $(1,2), (2,4), (3,6), (4,8), (5,10)$ |

If the cost goes down as the program sees the data, it is learning by this definition. Nothing more mystical than that.

## 2. Traditional programming vs machine learning

```text
Traditional programming     rules + data      ──►   answers

Machine learning            data + answers    ──►   rules (the model)
```

In traditional programming I write the rule (`return 2 * x`). In machine learning I give the program examples of inputs and outputs and it finds the rule. That is only worth doing when the rule is hard to write by hand (recognizing a digit, deciding whether a patient is sick) but examples are easy to collect.

## 3. The learning loop

The whole field runs on one loop. This was the key idea from my first day of notes, and it still holds for every model in the project:

```text
            ┌──────────────────────────────────────────────┐
            │                                              │
            ▼                                              │
     ┌────────────┐   ┌──────────────┐   ┌──────────────┐  │
     │  PREDICT   │──►│  COMPARE     │──►│   UPDATE     │──┘
     │  ŷ = f(x)  │   │  cost(ŷ, y)  │   │  w, b -= α·∇ │
     └────────────┘   └──────────────┘   └──────────────┘

   parameters (w, b) ──► model ──► prediction ──► cost ──► gradient ──► new parameters
```

1. **Predict:** the model turns inputs into outputs with its current parameters.
2. **Compare:** the cost function measures how far the predictions are from the truth.
3. **Update:** the gradient tells us which direction to move each parameter to reduce the cost; we take a small step that way.
4. **Repeat** until the cost stops improving.

Linear regression, logistic regression, and the neural network all run this exact loop. Only the model and the cost change. K-Means runs a similar loop without a "truth" to compare against.

## 4. Vocabulary

| Term | Meaning | In my code |
|---|---|---|
| **Model** | The function that maps inputs to outputs | `w * X + b`, `sigmoid(X @ weights + bias)` |
| **Parameters** | The numbers the model learns | `w`, `b`; `weights`, `bias`; `W1, b1, W2, b2` |
| **Features** | The inputs, one column per feature | `X` (1-D for linear regression, 2-D elsewhere) |
| **Labels / targets** | The answers we want to predict | `y` |
| **Training set** | The examples used to learn | the pairs $(x^{(i)}, y^{(i)})$, $i = 1 \dots m$ |
| **$m$** | Number of training examples | `m = X_array.size` / `X_array.shape[0]` |
| **Prediction** $\hat{y}$ | The model's output for an input | `predictions`, `probabilities`, `A2` |
| **Cost** $J$ | A single number measuring how wrong the model is on the whole training set | `compute_cost(...)` |
| **Gradient** $\nabla J$ | The partial derivative of the cost with respect to each parameter | `dw`, `db`, `dW2`, `db1`, … |
| **Hyperparameters** | Settings *I* choose, not the model | `learning_rate`, `iterations`, `k`, `hidden_size`, `epochs`, `random_state` |
| **Training / fitting** | Running the loop | `gradient_descent(...)`, `kmeans(...)`, `model.train(...)` |
| **Inference** | Using the trained model on new data | `predict(...)`, `predict_proba(...)` |

The distinction between **parameters** and **hyperparameters** matters: `w` and `b` are learned from data; the learning rate is a knob I turn.

## 5. The smallest complete example

Ten lines from the project show the entire pipeline: data, train, inspect, predict.

```python
import numpy as np
from ml_from_scratch.linear_regression import compute_cost, gradient_descent, predict

X = np.array([1, 2, 3, 4, 5], dtype=float)
y = np.array([2, 4, 6, 8, 10], dtype=float)      # the true rule is y = 2x

print(compute_cost(X, y, w=0.0, b=0.0))          # 22.0  ← cost before learning
w, b, costs = gradient_descent(X, y, learning_rate=0.01, iterations=1_000)
print(w, b, costs[-1])                           # 1.9738 0.0948 0.00081709
print(predict(np.array([10.0]), w, b))           # [19.83]  ← a value the model never saw
```

**From my code:** [linear_regression.py](https://github.com/NotJeje/ml-from-scratch/blob/main/src/ml_from_scratch/linear_regression.py)

The model never saw $x = 10$ during training, yet it predicts about 20. That is the point of learning a rule instead of memorizing examples — and also where things can go wrong (see [Model evaluation](../machine-learning/model-evaluation.md)).

## 6. What "learning" means (and does not mean)

- Learning = **adjusting parameters to lower a cost**. The model gets better only at what the cost measures.
- The cost is my definition of "better". If the cost is wrong, the model learns the wrong thing (see [Cost functions](../machine-learning/cost-functions.md)).
- Learning needs **examples that resemble the data the model will see later**. A model trained on $x \in [1, 5]$ is not guaranteed anything at $x = 1000$.
- A model that performs well on the data it was trained on has not necessarily learned anything general. That is why we hold data out (see [Model evaluation](../machine-learning/model-evaluation.md)).

## 7. The map

Andrew Ng's specialization starts with this split, and so do these notes:

```text
                 machine learning
                /       |        \
        supervised   unsupervised   reinforcement
        (labels)      (no labels)   (rewards)
           |              |              |
   regression          clustering    (not yet)
   classification      dim. reduction
           |              |
   linear, logistic   K-Means
   neural network
```

My project covers the left branch (supervised: regression and classification) and one algorithm of the middle branch (K-Means). Reinforcement learning is not in the project yet.

## Self-check

1. Name T, P and E for a spam filter.
2. What is the difference between a parameter and a hyperparameter? Give one of each from `gradient_descent`.
3. In the learning loop, what does the gradient tell you that the cost alone does not?
4. Why does `predict(np.array([10.0]), w, b)` work even though 10 was never in the training data?

<details>
<summary>Answers</summary>

1. T: classify an email as spam / not spam. P: fraction of emails correctly classified (or precision/recall). E: a set of emails already labelled spam / not spam.
2. A parameter is learned from data (`w`, `b`); a hyperparameter is chosen by me before training (`learning_rate`, `iterations`).
3. The cost says *how wrong* the model is; the gradient says *which direction* to move each parameter to get less wrong.
4. The model learned a general rule, $\hat y = wx + b$, and applies it to any input. It is not looking up stored answers. (Whether the answer is *good* that far from the training range is a separate question.)
</details>
