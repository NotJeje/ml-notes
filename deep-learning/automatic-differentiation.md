# Automatic differentiation

✅ **Status:** implemented in `ml-from-scratch` — `micrograd.py`, a tiny scalar autograd engine, with tests.

**Related:** [Backpropagation](backpropagation.md) · [Gradient descent](../machine-learning/gradient-descent.md) · [Neural networks](neural-networks.md)

**Source:** [micrograd.py](https://github.com/NotJeje/ml-from-scratch/blob/main/src/ml_from_scratch/micrograd.py) · [tests](https://github.com/NotJeje/ml-from-scratch/blob/main/tests/test_micrograd.py) · inspired by Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd)

---

## 1. Three ways to get a derivative

| Method | How | Pros | Cons |
|---|---|---|---|
| **Numerical** | Finite differences: $\frac{f(x + \varepsilon) - f(x - \varepsilon)}{2\varepsilon}$ | Trivial to write | One extra evaluation per parameter (two), approximate, slow — but great for *checking* |
| **Symbolic** | Manipulate the expression tree into a derivative expression | Exact | Expressions blow up; you get one giant formula instead of reusable pieces |
| **Automatic** | Track every elementary operation and apply the chain rule to each | Exact, efficient, no hand derivation | Needs the program to be built out of tracked operations |

Automatic differentiation has two modes:

- **Forward mode** — propagate derivatives *along* the computation. One pass gives the derivative with respect to **one** input.
- **Reverse mode** — propagate gradients backwards from the output. One pass gives the derivative with respect to **every** input.

Reverse mode is the one that matters for machine learning, where there is one scalar loss and thousands of parameters. **Backpropagation is reverse-mode automatic differentiation applied to a neural network.**

## 2. The `Value` class

My engine has one class. A `Value` wraps a float and remembers how it was produced:

```python
class Value:
    def __init__(self, data, _children=(), _op=""):
        self.data = float(data)                  # the number itself
        self.grad = 0.0                         # dL/d(self), filled by backward()
        self._prev = set(_children)             # the Values this one was made from
        self._op = _op                          # "+", "*", "**2", "tanh", "ReLU" — for printing
        self._backward = lambda: None           # how to push self.grad to the children
```

Each arithmetic operation creates a new `Value`, records its children, and defines a closure that knows how to pass the gradient back to them. The closure is the chain rule, written once per operation.

```python
def __mul__(self, other):
    other = other if isinstance(other, Value) else Value(other)
    out = Value(self.data * other.data, (self, other), "*")

    def backward():
        self.grad += other.data * out.grad      # d(a·b)/da = b
        other.grad += self.data * out.grad      # d(a·b)/db = a

    out._backward = backward
    return out
```

Operations implemented: `+`, `*`, `-`, `/`, `** power`, `tanh`, `relu` (plus the reflected variants `radd`, `rmul`, `rsub` so `2 * a` and `1 - a` work).

| Operation | Local derivative pushed to the child |
|---|---|
| `a + b` | 1 to each |
| `a * b` | `b.data` to `a`, `a.data` to `b` |
| `a ** p` | `p · a^(p−1)` |
| `tanh(a)` | `1 − tanh(a)²` |
| `relu(a)` | 1 if `a.data > 0` else 0 |
| `a / b` | `a * b**-1` |
| `-a` | `a * -1.0` |

## 3. A worked example

The test case: $a = 2$, $b = 3$, $c = a\cdot b + a$.

```text
      a=2 ──┐ ┌──────┐
             ✱ ─► (6) ─┐
      b=3 ──┘          ＋ ─► c = 8
      a=2 ────────────┘

c.backward():   c.grad = 1
  ＋ pushes 1 to each input:  (a·b).grad = 1,  a.grad = 1
  ✱ pushes  b.data·1 = 3 to a,  a.data·1 = 2 to b
  ─────────────────────────────────────────────────
  a.grad = 1 (from ＋) + 3 (from ✱) = 4      ← check: ∂c/∂a = b + 1 = 4 ✓
  b.grad = 2                                    ← check: ∂c/∂b = a = 2 ✓
```

```python
a, b = Value(2.0), Value(3.0)
c = a * b + a
c.backward()
assert c.data == 8.0 and a.grad == 4.0 and b.grad == 2.0     # test_micrograd.py
```

Two things to notice:

- **`a` appears twice**, and its gradient is the *sum* of the contributions from both paths. That is why every closure uses `+=` and never `=`.
- `backward()` is called on the **output**; the gradient flows away from it.

## 4. `backward()`: topological order

```python
def backward(self):
    topo, visited = [], set()
    def build(node):
        if node not in visited:
            visited.add(node)
            for child in node._prev:
                build(child)
            topo.append(node)                   # appended AFTER its children
    build(self)
    self.grad = 1.0                             # dL/dL = 1
    for node in reversed(topo):                 # output first, inputs last
        node._backward()
```

- **Topological sort** orders the nodes so that every node comes after all of its children (inputs). Reversing that list means outputs are processed first.
- This order is essential: a node's `_backward()` pushes **its own** gradient to its children, so that gradient must be complete before the node runs. Processing in reverse topological order guarantees that every contribution has arrived.
- `self.grad = 1.0` seeds the recursion: the derivative of the loss with respect to itself is 1.

The recursion is depth-first over the graph; for very deep graphs Python's recursion limit would bite, but for a teaching engine it is fine.

## 5. Using it for gradient descent

No formulas needed: build the loss from `Value`s, call `backward()`, step against `.grad`.

```python
w = Value(0.0)
for step in range(5):
    loss = (w - 5.0) ** 2
    loss.backward()
    w = Value(w.data - 0.1 * w.grad)
```

| step | w | loss | w.grad |
|---|---|---|---|
| 0 | 0.0000 | 25.0000 | −10.0 |
| 1 | 1.0000 | 16.0000 | −8.0 |
| 2 | 1.8000 | 10.2400 | −6.4 |
| 3 | 2.4400 | 6.5536 | −5.12 |
| 4 | 2.9520 | 4.1943 | −4.096 |

$w$ walks towards 5, and `w.grad` equals $2(w - 5)$ at every step — which the engine never knew; it only knew the rules for `-` and `**`.

## 6. How this relates to `neural_network.py`

| | `neural_network.py` | `micrograd.py` |
|---|---|---|
| Data | NumPy arrays (whole batch at once) | one scalar per `Value` |
| Gradients | written by hand (`dZ2 = probabilities - y`, …) | built from the graph |
| Speed | fast (vectorized) | slow (Python objects) |
| Purpose | actually train a model | show where the hand-written rules come from |

Both compute the same thing: the chain rule through `linear → tanh → linear → sigmoid → loss`. The autograd engine makes it explicit that each backward line in `train()` is "gradient from above × local derivative". Real frameworks (PyTorch, JAX) do exactly this with tensors instead of scalars — see the PyTorch autograd tutorial in [Resources](../resources/books-and-documentation.md).

## 7. Limitations of my engine

- Scalars only — no vectors, matrices or broadcasting.
- `**` accepts only a plain number as exponent (not a `Value`), so $x^y$ with both variable is not supported.
- Recursion-based topological sort; no handling of extremely deep graphs.
- No `exp`, `log`, `sigmoid` ops (they can be built from the existing ones, but not directly).
- No visualization of the graph (the `_op` labels are there for it, but no `draw_dot` yet).

## Self-check

1. Why is reverse mode preferred over forward mode for training neural networks?
2. Why does every `_backward` closure use `+=` rather than `=`?
3. What does the topological sort guarantee, and why do we iterate over it in reverse?
4. For `d = a * a` with `a = 3`, what is `a.grad` after `d.backward()`, and why?
5. Which lines in `neural_network.py` correspond to `tanh`'s `_backward` closure in `micrograd.py`?

<details>
<summary>Answers</summary>

1. One reverse pass yields the derivative with respect to every parameter. Forward mode gives the derivative with respect to one input per pass — hopeless with thousands of parameters and one loss.
2. Because a variable may be used more than once; the gradient contributions from every path must accumulate. `=` would overwrite earlier contributions.
3. That every node appears after all of its children. Iterating in reverse puts outputs first, so when a node pushes its gradient to its children, its own gradient is already complete.
4. 6. Both paths (a as each factor) contribute 3, and 3 + 3 = 6 = 2a, the true derivative of $a^2$.
5. `dZ1 = dA1 * (1 - cache["A1"] ** 2)` — the same local derivative, $1 - \tanh^2$, applied elementwise to the whole batch.
</details>
