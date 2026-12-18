# Useful links

📝 **Status:** pages I keep open while studying or coding. All links checked on Dec 18, 2026.

**Related:** [Courses](courses.md) · [Books and documentation](books-and-documentation.md)

---

## Reference

| Page | Why it is here |
|---|---|
| [Google Machine Learning glossary](https://developers.google.com/machine-learning/glossary) | when a term appears in a paper or a video and I only half remember it |
| [The Matrix Calculus You Need For Deep Learning](https://explained.ai/matrix-calculus/) (Parr & Howard) | the derivation of gradients like $\frac1m X^\top(\hat y - y)$ without index soup; read alongside [Backpropagation](../deep-learning/backpropagation.md) |
| [Google ML Crash Course — Accuracy](https://developers.google.com/machine-learning/crash-course/classification/accuracy) · [Precision and recall](https://developers.google.com/machine-learning/crash-course/classification/precision-and-recall) | short written versions of the [Model evaluation](../machine-learning/model-evaluation.md) §3 material |
| [Google ML Crash Course — Loss](https://developers.google.com/machine-learning/crash-course/linear-regression/loss) | the same for [Cost functions](../machine-learning/cost-functions.md) |

## Datasets

| Page | Notes |
|---|---|
| [UCI — Heart Disease (Cleveland)](https://archive.ics.uci.edu/dataset/45/heart+disease) | 303 rows, 13 features + `goal` (0–4). Missing values are written as `?` in 6 rows (4 in `ca`, 2 in `thal`), and the file has no header. `pd.read_csv(path, header=None, names=[…], na_values=["?"])`. CC BY 4.0. This is the dataset `load_binary_csv` was written for — see [Data preprocessing](../python-for-ml/data-preprocessing.md) §11 |
| [Kaggle — Heart Disease Dataset](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset) | a *different*, cleaned version: 1 025 rows, `target` already 0/1, no missing values. Easier to start with, but it is not the 303-row Cleveland file |

## Tools

| Page | Use |
|---|---|
| [Desmos graphing calculator](https://www.desmos.com/calculator) | plot sigmoid, tanh, $-\log p$ or $(w-5)^2$ and drag a point to *see* the derivative; the fastest way to check intuition in [Activation functions](../deep-learning/activation-functions.md) and [Loss functions](../deep-learning/loss-functions.md) |
| [Google Colab](https://colab.research.google.com/) | run the demos in a browser when NumPy / matplotlib are not installed locally |

## Practice

| Page | Use |
|---|---|
| [LeetCode problem set](https://leetcode.com/problemset/) | the Python problem-solving practice from the Sep 28 / Oct 4 journal entries — start at "easy" |
| [Kaggle Learn](https://www.kaggle.com/learn) | short hands-on tutorials (Python, pandas, intro to ML) that match the next steps in [Challenges and lessons](../practical-learning/challenges-and-lessons.md) §4 |

## My repositories

| Repository | What |
|---|---|
| [NotJeje/ml-from-scratch](https://github.com/NotJeje/ml-from-scratch) | the code these notes are built around |
| [NotJeje/ml-notes](https://github.com/NotJeje/ml-notes) | these notes |
