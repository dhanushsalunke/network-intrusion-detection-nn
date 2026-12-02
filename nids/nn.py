"""A small multi-layer perceptron implemented from scratch with NumPy.

Everything needed for training lives here: dense layers, ReLU, inverted
dropout, a numerically stable softmax cross-entropy loss (with optional class
weights), the Adam optimiser, mini-batch training with early stopping, and
save/load to a single ``.npz`` file. No deep-learning framework is used.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import numpy as np


# --------------------------------------------------------------------------
# Layers
# --------------------------------------------------------------------------
class Dense:
    """Fully connected layer: y = x @ W + b (He initialisation)."""

    def __init__(self, n_in: int, n_out: int, rng: np.random.Generator):
        self.W = rng.normal(0.0, np.sqrt(2.0 / n_in), size=(n_in, n_out))
        self.b = np.zeros(n_out)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._x: np.ndarray | None = None

    def forward(self, x: np.ndarray, training: bool) -> np.ndarray:
        self._x = x
        return x @ self.W + self.b

    def backward(self, grad: np.ndarray) -> np.ndarray:
        self.dW = self._x.T @ grad
        self.db = grad.sum(axis=0)
        return grad @ self.W.T

    def params(self):
        return [("W", self.W, self.dW), ("b", self.b, self.db)]


class ReLU:
    def __init__(self):
        self._mask: np.ndarray | None = None

    def forward(self, x: np.ndarray, training: bool) -> np.ndarray:
        self._mask = x > 0
        return x * self._mask

    def backward(self, grad: np.ndarray) -> np.ndarray:
        return grad * self._mask

    def params(self):
        return []


class Dropout:
    """Inverted dropout: scales at train time so inference needs no change."""

    def __init__(self, rate: float, rng: np.random.Generator):
        self.rate = rate
        self.rng = rng
        self._mask: np.ndarray | None = None

    def forward(self, x: np.ndarray, training: bool) -> np.ndarray:
        if not training or self.rate == 0.0:
            self._mask = None
            return x
        keep = 1.0 - self.rate
        self._mask = (self.rng.random(x.shape) < keep) / keep
        return x * self._mask

    def backward(self, grad: np.ndarray) -> np.ndarray:
        return grad if self._mask is None else grad * self._mask

    def params(self):
        return []


# --------------------------------------------------------------------------
# Loss
# --------------------------------------------------------------------------
def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)  # stability
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def softmax_cross_entropy(
    logits: np.ndarray, y: np.ndarray, class_weight: np.ndarray | None = None
) -> tuple[float, np.ndarray]:
    """Weighted mean cross-entropy and its gradient w.r.t. the logits."""
    n = logits.shape[0]
    probs = softmax(logits)
    w = np.ones(n) if class_weight is None else class_weight[y]
    w_sum = w.sum()
    log_p = np.log(np.clip(probs[np.arange(n), y], 1e-12, None))
    loss = float(-(w * log_p).sum() / w_sum)
    grad = probs.copy()
    grad[np.arange(n), y] -= 1.0
    grad *= (w / w_sum)[:, None]
    return loss, grad


# --------------------------------------------------------------------------
# Optimiser
# --------------------------------------------------------------------------
class Adam:
    def __init__(self, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0):
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.weight_decay = weight_decay
        self.t = 0
        self.m: dict[int, np.ndarray] = {}
        self.v: dict[int, np.ndarray] = {}

    def step(self, params):
        self.t += 1
        for name, p, g in params:
            key = id(p)
            if self.weight_decay and name == "W":  # L2 on weights only
                g = g + self.weight_decay * p
            if key not in self.m:
                self.m[key] = np.zeros_like(p)
                self.v[key] = np.zeros_like(p)
            self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * g
            self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * g * g
            m_hat = self.m[key] / (1 - self.beta1 ** self.t)
            v_hat = self.v[key] / (1 - self.beta2 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)  # in-place


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
@dataclass
class History:
    train_loss: list = field(default_factory=list)
    val_loss: list = field(default_factory=list)
    val_acc: list = field(default_factory=list)
    best_epoch: int = 0
    seconds: float = 0.0


class MLP:
    """Feed-forward classifier. ``hidden=[]`` gives multinomial logistic regression."""

    def __init__(self, n_in: int, hidden: list[int], n_out: int,
                 dropout: float = 0.0, seed: int = 0):
        self.config = {"n_in": n_in, "hidden": list(hidden), "n_out": n_out,
                       "dropout": dropout, "seed": seed}
        rng = np.random.default_rng(seed)
        self._rng = rng
        self.layers = []
        sizes = [n_in, *hidden]
        for a, b in zip(sizes[:-1], sizes[1:]):
            self.layers += [Dense(a, b, rng), ReLU()]
            if dropout > 0:
                self.layers.append(Dropout(dropout, rng))
        self.layers.append(Dense(sizes[-1], n_out, rng))

    # -- core passes -------------------------------------------------------
    def forward(self, X: np.ndarray, training: bool = False) -> np.ndarray:
        out = X
        for layer in self.layers:
            out = layer.forward(out, training)
        return out

    def backward(self, grad: np.ndarray) -> None:
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def params(self):
        return [p for layer in self.layers for p in layer.params()]

    @property
    def n_params(self) -> int:
        return sum(p.size for _, p, _ in self.params())

    # -- inference ---------------------------------------------------------
    def predict_proba(self, X: np.ndarray, batch_size: int = 8192) -> np.ndarray:
        return np.vstack([softmax(self.forward(X[i:i + batch_size]))
                          for i in range(0, len(X), batch_size)])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)

    def loss(self, X, y, class_weight=None) -> float:
        return softmax_cross_entropy(self.forward(X), y, class_weight)[0]

    # -- training ----------------------------------------------------------
    def fit(self, X, y, X_val, y_val, *, epochs=30, batch_size=256, lr=1e-3,
            weight_decay=1e-4, class_weight=None, patience=5, verbose=True) -> History:
        opt = Adam(lr=lr, weight_decay=weight_decay)
        hist = History()
        best_val, best_state, bad_epochs = np.inf, self._state(), 0
        t0 = time.perf_counter()
        n = len(X)
        for epoch in range(1, epochs + 1):
            order = self._rng.permutation(n)
            running = 0.0
            for i in range(0, n, batch_size):
                idx = order[i:i + batch_size]
                logits = self.forward(X[idx], training=True)
                loss, grad = softmax_cross_entropy(logits, y[idx], class_weight)
                self.backward(grad)
                opt.step(self.params())
                running += loss * len(idx)
            val_loss = self.loss(X_val, y_val, class_weight)
            val_acc = float((self.predict(X_val) == y_val).mean())
            hist.train_loss.append(running / n)
            hist.val_loss.append(val_loss)
            hist.val_acc.append(val_acc)
            if verbose:
                print(f"  epoch {epoch:3d}  train_loss={running / n:.4f}  "
                      f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}")
            if val_loss < best_val - 1e-5:
                best_val, best_state, bad_epochs = val_loss, self._state(), 0
                hist.best_epoch = epoch
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    if verbose:
                        print(f"  early stopping (best epoch {hist.best_epoch})")
                    break
        self._load_state(best_state)
        hist.seconds = time.perf_counter() - t0
        return hist

    # -- persistence -------------------------------------------------------
    def _state(self) -> list[np.ndarray]:
        return [p.copy() for _, p, _ in self.params()]

    def _load_state(self, state) -> None:
        for (_, p, _), saved in zip(self.params(), state):
            p[...] = saved

    def save(self, path: str) -> None:
        arrays = {f"p{i}": p for i, (_, p, _) in enumerate(self.params())}
        np.savez(path, config=json.dumps(self.config), **arrays)

    @classmethod
    def load(cls, path: str) -> "MLP":
        with np.load(path) as data:
            model = cls(**json.loads(str(data["config"])))
            model._load_state([data[f"p{i}"] for i in range(len(model.params()))])
        return model
