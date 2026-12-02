import numpy as np
import pytest

from nids.data import Preprocessor, encode_labels, FEATURES
from nids.metrics import report
from nids.nn import MLP, softmax, softmax_cross_entropy


def test_softmax_is_stable_for_large_logits():
    p = softmax(np.array([[1000.0, 1000.0, -1000.0]]))
    assert np.allclose(p, [[0.5, 0.5, 0.0]])


@pytest.mark.parametrize("weighted", [False, True])
def test_backprop_matches_numerical_gradient(weighted):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(6, 5))
    y = np.array([0, 1, 2, 1, 0, 2])
    cw = np.array([1.0, 2.0, 0.5]) if weighted else None
    model = MLP(5, [7, 4], 3, dropout=0.0, seed=1)

    _, grad = softmax_cross_entropy(model.forward(X), y, cw)
    model.backward(grad)
    eps = 1e-6
    for _, p, g in model.params():
        analytic = g.copy()
        numeric = np.zeros_like(p)
        it = np.nditer(p, flags=["multi_index"])
        for _ in it:
            idx = it.multi_index
            old = p[idx]
            p[idx] = old + eps; up = model.loss(X, y, cw)
            p[idx] = old - eps; down = model.loss(X, y, cw)
            p[idx] = old
            numeric[idx] = (up - down) / (2 * eps)
        assert np.allclose(analytic, numeric, atol=1e-6, rtol=1e-4)


def test_mlp_learns_nonlinear_xor_problem():
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(2000, 2))
    y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(np.int64)  # not linearly separable
    model = MLP(2, [16, 16], 2, seed=0)
    model.fit(X[:1600], y[:1600], X[1600:], y[1600:], epochs=60, batch_size=64,
              lr=1e-2, weight_decay=0.0, patience=60, verbose=False)
    assert (model.predict(X[1600:]) == y[1600:]).mean() > 0.95
    # a linear model (no hidden layers) cannot solve XOR
    linear = MLP(2, [], 2, seed=0)
    linear.fit(X[:1600], y[:1600], X[1600:], y[1600:], epochs=30, lr=1e-2,
               weight_decay=0.0, verbose=False)
    assert (linear.predict(X[1600:]) == y[1600:]).mean() < 0.7


def test_save_load_roundtrip(tmp_path):
    model = MLP(4, [8], 3, dropout=0.1, seed=3)
    X = np.random.default_rng(1).normal(size=(10, 4))
    path = tmp_path / "m.npz"
    model.save(str(path))
    loaded = MLP.load(str(path))
    assert np.allclose(model.predict_proba(X), loaded.predict_proba(X))


def _row(proto="tcp", service="http", flag="SF", src_bytes="100"):
    row = ["0"] * len(FEATURES)
    row[1], row[2], row[3], row[4] = proto, service, flag, src_bytes
    return row


def test_preprocessor_handles_unseen_categories(tmp_path):
    prep = Preprocessor().fit([_row(), _row("udp", "dns", "S0", "5000")])
    X = prep.transform([_row("icmp", "never_seen", "REJ")])
    onehot = X[0, len(FEATURES) - 3:]
    assert onehot.sum() == 0  # unseen categories -> all-zero block
    assert np.isfinite(X).all()
    path = tmp_path / "p.json"
    prep.save(str(path))
    assert np.allclose(Preprocessor.load(str(path)).transform([_row()]), prep.transform([_row()]))


def test_label_encoding_and_metrics():
    raw = ["normal", "neptune", "nmap", "guess_passwd", "rootkit", "apache2"]
    assert encode_labels(raw, "binary").tolist() == [0, 1, 1, 1, 1, 1]
    assert encode_labels(raw, "multiclass").tolist() == [0, 1, 2, 3, 4, 1]
    rep = report(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), ["normal", "attack"])
    assert rep["accuracy"] == 0.75
    assert rep["detection_rate"] == 1.0
    assert rep["false_alarm_rate"] == 0.5
