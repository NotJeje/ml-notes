# Books and documentation

📝 **Status:** documentation is used constantly; the books are mostly on the list. All links checked on Dec 18, 2026.

**Related:** [Courses](courses.md) · [Useful links](useful-links.md) · [Implementation notes](../practical-learning/implementation-notes.md)

---

## 1. Official documentation

### Python

| Page | Use |
|---|---|
| [The Python tutorial](https://docs.python.org/3/tutorial/) | the basics I listed on Sep 28: loops, functions, lists |
| [`csv` module](https://docs.python.org/3/library/csv.html) | what `load_binary_csv` is built on (`csv.DictReader`) |
| [Packaging Python projects](https://packaging.python.org/en/latest/tutorials/packaging-projects/) | `pyproject.toml`, src layout, `pip install -e .` |

### NumPy

| Page | Use |
|---|---|
| [The absolute basics for beginners](https://numpy.org/doc/stable/user/absolute_beginners.html) | arrays, shape, dtype — [NumPy](../python-for-ml/numpy.md) §1–2 |
| [Quickstart](https://numpy.org/doc/stable/user/quickstart.html) | the broader tour |
| [Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html) | the rules behind `X[:, None, :] - centroids[None, :, :]` |
| [`numpy.matmul`](https://numpy.org/doc/stable/reference/generated/numpy.matmul.html) | the `@` operator and its shape rules |
| [`numpy.random.Generator`](https://numpy.org/doc/stable/reference/random/generator.html) | `default_rng`, `normal`, `integers`, `choice`, `permutation` |
| [`numpy.argmin`](https://numpy.org/doc/stable/reference/generated/numpy.argmin.html) | cluster assignment |
| [`numpy.clip`](https://numpy.org/doc/stable/reference/generated/numpy.clip.html) | the stability guards |
| [`numpy.linalg.norm`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html) | the K-Means convergence test |

### pandas

| Page | Use |
|---|---|
| [10 minutes to pandas](https://pandas.pydata.org/docs/user_guide/10min.html) | the whole of [pandas](../python-for-ml/pandas.md) in official form |

### Matplotlib

| Page | Use |
|---|---|
| [Quick start guide](https://matplotlib.org/stable/users/explain/quick_start.html) | the convergence and scatter plots in the demos |

### Testing and linting

| Page | Use |
|---|---|
| [pytest documentation](https://docs.pytest.org/en/stable/) | the test suite, `pythonpath`, `addopts` |
| [Ruff documentation](https://docs.astral.sh/ruff/) · [rule list](https://docs.astral.sh/ruff/rules/) | the `E, F, I, B, UP` selection in `pyproject.toml` |

### scikit-learn (dataset only — nothing in the project is trained with it)

| Page | Use |
|---|---|
| [`load_digits`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) | the 0-vs-1 subset used by the neural-network demo |
| [Cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html) | reading for the k-fold section of [Model evaluation](../machine-learning/model-evaluation.md) |
| [Silhouette analysis](https://scikit-learn.org/stable/auto_examples/cluster/plot_kmeans_silhouette_analysis.html) | reading for choosing $k$ in [K-Means](../machine-learning/k-means.md) |
| [`confusion_matrix`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html) | the layout I follow in [Model evaluation](../machine-learning/model-evaluation.md) §3 |

### PyTorch (not used — for perspective)

| Page | Use |
|---|---|
| [Autograd tutorial](https://pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html) | what a production autograd engine looks like next to my scalar one ([Automatic differentiation](../deep-learning/automatic-differentiation.md)) |

### GitHub

| Page | Use |
|---|---|
| [Writing mathematical expressions](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/writing-mathematical-expressions) | the `$…$` / `$$…$$` syntax used on every page of these notes |

## 2. Books

| Book | Link | Status | Why it is on the list |
|---|---|---|---|
| **Mathematics for Machine Learning** — Deisenroth, Faisal, Ong (Cambridge, 2020) | <https://mml-book.github.io/> (free PDF) | reference | the linear algebra, calculus and probability behind the formulas; the chapter on calculus is the one to read before [Backpropagation](../deep-learning/backpropagation.md) |
| **Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow** — Aurélien Géron | <https://github.com/ageron/handson-ml3> (notebooks) | on the list | the practical counterpart to these notes: the same algorithms with real data and a real pipeline (the gap listed in [Challenges and lessons](../practical-learning/challenges-and-lessons.md) §4) |
| **Deep Learning** — Goodfellow, Bengio, Courville (MIT Press, 2016) | <https://www.deeplearningbook.org/> | on the list | the reference for parts 2–3 once the network in `neural_network.py` feels small |
| **Pattern Recognition and Machine Learning** — Bishop (Springer, 2006) | — | reference, not started | the Bayesian view of the same material; heavy, but precise |

A note on order: the specialization first, the from-scratch project alongside it, then Géron for practice, then MML / Goodfellow for depth. Reading all four at once is how nothing gets read.

## 3. What "using the documentation" looks like for me

- Before writing a NumPy line with shapes I am unsure about: write the shapes in a comment, then check [`numpy.matmul`](https://numpy.org/doc/stable/reference/generated/numpy.matmul.html).
- Before trusting a random result: check [`numpy.random.Generator`](https://numpy.org/doc/stable/reference/random/generator.html) that the method takes the arguments I think it does (`rng.choice(..., p=...)` in K-Means++).
- When a test fails: read the pytest output, not the internet first.
- When ruff complains: look the code up in the [rule list](https://docs.astral.sh/ruff/rules/) once; after that you remember it.
