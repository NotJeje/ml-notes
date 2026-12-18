# Model evaluation

🚧 **Status:** partially implemented — accuracy (`accuracy_score`), a train/test split in the neural-network demo, and cost/inertia histories exist; regression metrics beyond the cost, precision/recall, and cross-validation are not implemented yet.

**Related:** [Cost functions](cost-functions.md) · [Linear regression](linear-regression.md) · [Logistic regression](logistic-regression.md) · [K-Means](k-means.md) · [Data preprocessing](../python-for-ml/data-preprocessing.md)

---

## 1. The question evaluation answers

A low cost on the training set only says the model fits the data it already saw. The real question is: **how will it do on data it has never seen?** That property is called **generalization**, and measuring it requires data the model did not train on.

```text
all data ──► shuffle ──► ┌─────────────┬──────────┐
                        │  train set  │ test set │
                        │   ~80 %     │   ~20 %  │
                        └──────┬──────┴────┬─────┘
                               │           │
                          fit the model   use ONCE to
                          (and scaler,    estimate
                           imputer, …)    performance
```

Rules:

1. **Split before doing anything that learns from the data** — scaling, imputation, feature selection included. Otherwise information from the test set leaks into training (**data leakage**).
2. **Evaluate on the test set once**, at the end. If you tune hyperparameters against the test set, it stops being a fair test; use a third split (validation) or cross-validation.

### From my code — the only split in the project

```python
rng = np.random.default_rng(42)
indices = rng.permutation(len(X))
split = int(0.8 * len(X))
train_idx, test_idx = indices[:split], indices[split:]
model.train(X_train, y_train, epochs=1_500)
accuracy = np.mean(model.predict(X_test) == y_test)     # measured on unseen points
```

The linear- and logistic-regression demos **do not** split: they report the training cost and accuracy. Those numbers say nothing about generalization and should not be read as performance.

## 2. Regression metrics

For a held-out set with errors $e_i = \hat y_i - y_i$:

| Metric | Formula | In words | Range | Penalizes big errors |
|---|---|---|---|---|
| **MSE** | $\frac{1}{m}\sum e_i^2$ | mean squared error | $[0, \infty)$ | strongly (quadratic) |
| **RMSE** | $\sqrt{\text{MSE}}$ | same units as $y$ | $[0, \infty)$ | strongly |
| **MAE** | $\frac{1}{m}\sum \lvert e_i \rvert$ | average absolute miss, units of $y$ | $[0, \infty)$ | linearly |
| **$R^2$** | $1 - \frac{\sum e_i^2}{\sum (y_i - \bar y)^2}$ | fraction of the variance explained | usually $[0, 1]$; can be negative | — |

$R^2$ compares the model against the dumbest possible baseline, predicting $\bar y$ for everything: 1 is perfect, 0 is no better than the mean, negative is worse than the mean.

**Example** — linear regression on the demo data after 2 000 iterations ($w = 1.9952$, $b = 0.0175$), measured on the same five points (so: a fit check, not a generalization estimate):

| Metric | Value |
|---|---|
| MSE | 0.000055 |
| RMSE | 0.0074 |
| MAE | 0.0064 |
| $R^2$ | 0.999993 |

Note the relationship: my training cost is half the MSE — $J = 0.0000277 = \text{MSE}/2$. The cost is the thing being minimized; the metrics are the thing being reported.

## 3. Classification metrics

### The confusion matrix

|  | Predicted 0 | Predicted 1 |
|---|---|---|
| **Actual 0** | TN (true negative) | FP (false positive) |
| **Actual 1** | FN (false negative) | TP (true positive) |

Every classification metric is a function of these four counts.

| Metric | Formula | Answers |
|---|---|---|
| **Accuracy** | $\frac{TP + TN}{TP + TN + FP + FN}$ | What fraction did I get right? |
| **Precision** | $\frac{TP}{TP + FP}$ | Of the ones I called positive, how many really were? |
| **Recall** (sensitivity) | $\frac{TP}{TP + FN}$ | Of the real positives, how many did I catch? |
| **F1** | $2\,\frac{P \cdot R}{P + R}$ | Harmonic mean: high only if both are |

### Accuracy lies on imbalanced data

1 000 patients, 10 sick. A model that says "healthy" every time:

$$
\text{accuracy} = \frac{990}{1000} = 99\,\%
$$

and it catches **zero** sick patients: recall 0, precision undefined (no positive predictions). Accuracy rewards the useless model. The demo version of this in [Experiments](../practical-learning/experiments.md) §7 uses 100 patients and gets 0.99 the same way.

### Precision and recall pull in opposite directions

Lowering the threshold finds more positives (recall up) but lets in more false positives (precision down). Measured on the logistic-regression synthetic demo (400 points, trained model):

| Threshold | Precision | Recall | Accuracy |
|---|---|---|---|
| 0.3 | 0.710 | 0.883 | 0.785 |
| 0.5 | 0.812 | 0.817 | 0.833 |
| 0.7 | 0.891 | 0.639 | 0.802 |

Which row is "best" depends on the problem:

- **Screening for a dangerous disease** → recall matters: a missed case is costly. Lower the threshold.
- **Spam filtering** → precision matters: sending a real email to spam is costly. Raise the threshold.
- **No strong preference** → F1, or 0.5.

This is also why the code separates `predict_proba` from `predict(threshold=...)`: the threshold is a decision made after training, and it should be tuned on a validation set, never on the test set.

### One number across all thresholds: ROC AUC

The ROC curve plots recall against the false-positive rate for every threshold; the area under it (AUC) is 1.0 for a perfect ranker and 0.5 for random guessing. Not implemented, but it is the standard summary when you do not want to pick a threshold yet.

## 4. Cross-validation

With small datasets, one 80/20 split is noisy — the score depends on which examples landed in the test set. **K-fold cross-validation** splits the data into $k$ parts, trains $k$ times (each part takes a turn as the test set), and averages the $k$ scores. Every example is tested exactly once, and the spread of the $k$ scores tells you how stable the model is.

```text
fold 1:  [test][train][train][train][train]
fold 2:  [train][test][train][train][train]
fold 3:  [train][train][test][train][train]
fold 4:  [train][train][train][test][train]
fold 5:  [train][train][train][train][test]
                                    average the 5 scores
```

Costs $k$× the training time. Not implemented in the project; it is on the list.

## 5. Overfitting, underfitting, bias and variance

| | Training score | Test score | Diagnosis | Fix |
|---|---|---|---|---|
| Underfitting (high bias) | bad | bad | the model is too simple to capture the pattern | more features, a more flexible model, train longer |
| Good fit | good | good, close to training | — | — |
| Overfitting (high variance) | very good | much worse | the model memorized the training data, noise included | more data, regularization, a simpler model, early stopping |

The **gap** between training and test performance is the signal. A model with 99 % train and 70 % test is overfitting even though 99 % looks impressive.

Where overfitting shows up in my project:

- Linear regression on five points cannot overfit much (two parameters), but a high-degree polynomial on five points would pass through all of them perfectly and generalize badly.
- The neural network has no regularization and trains for a fixed number of epochs; with enough hidden units and epochs it can memorize the training set. The XOR test trains and tests on the same four points, so it proves the network *can* learn XOR, not that it generalizes.
- K-Means "overfits" when $k$ is too large: every point becomes its own cluster.

## 6. Evaluating unsupervised models

No labels, so no accuracy. Options:

| Method | Idea | Status |
|---|---|---|
| **Inertia** | Sum of squared distances to assigned centroids; lower is tighter | Implemented (`history`); but it always drops with $k$, so it only helps via the elbow (see [K-Means](k-means.md) §5) |
| **Silhouette score** | For each point, compare its distance to its own cluster with its distance to the nearest other cluster, in $[-1, 1]$ | Not implemented |
| **External check** | If you *do* have labels (held aside), compare clusters to classes | Not implemented |
| **Looking at it** | Plot the clusters | The `main()` demo does this |

## 7. What the project has and lacks

| Capability | Status |
|---|---|
| Cost and loss histories (training diagnostics) | ✅ every model |
| Accuracy | ✅ `accuracy_score` |
| Train/test split | ✅ neural-network demo only |
| MSE / RMSE / MAE / $R^2$ as functions | ❌ (computed by hand for these notes) |
| Confusion matrix, precision, recall, F1 | ❌ |
| Threshold tuning on a validation set | ❌ |
| Cross-validation | ❌ |
| ROC AUC | ❌ |
| Silhouette | ❌ |

Adding a small `metrics.py` with these is the natural next step: it is simple, and it turns every demo into an honest evaluation.

## Self-check

1. Why must the scaler be fit on the training set only?
2. A model has 99 % accuracy. When is that impressive and when is it a warning sign?
3. For a cancer screening test, do you prefer high precision or high recall? For a spam filter?
4. Training accuracy 98 %, test accuracy 72 %. What is happening and what are two fixes?
5. Why is reporting the logistic-regression demo's 0.833 not an evaluation of generalization?

<details>
<summary>Answers</summary>

1. Because the scaler would then "see" the test set's mean and variance, and that information would flow into the training data. The test set must stay unseen by anything that is learned from data.
2. A warning sign when the classes are imbalanced (99 % may just be the majority class, like the "always healthy" predictor) or when it is measured on the training set. Impressive when it is held-out, the classes are balanced or you have also checked precision/recall, and the baseline was hard to beat.
3. Screening: recall — missing a sick patient is the costly error. Spam: precision — losing a real email is the costly error.
4. Overfitting (high variance). Fixes: more training data, regularization (L2, dropout), a smaller model, fewer epochs (early stopping), or augmentation.
5. Because it is computed on the same 400 points the model was trained on. It measures fit, not generalization; a held-out split would be needed.
</details>
