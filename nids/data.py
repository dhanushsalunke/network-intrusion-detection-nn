"""Loading and preprocessing for the NSL-KDD network-intrusion dataset.

Each record describes one network connection with 41 features (protocol,
service, byte counts, error rates, host-level traffic statistics, ...)
followed by a label (``normal`` or an attack name) and a difficulty score.
"""

from __future__ import annotations

import csv
import json
import os
import urllib.request

import numpy as np

DATA_URL = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/{name}"
TRAIN_FILE = "KDDTrain+.txt"
TEST_FILE = "KDDTest+.txt"

FEATURES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
]
CATEGORICAL = ["protocol_type", "service", "flag"]

# Standard grouping of individual attacks into the four NSL-KDD categories.
# The test set deliberately contains attacks that never appear in training.
ATTACK_CATEGORY = {
    **dict.fromkeys(["back", "land", "neptune", "pod", "smurf", "teardrop",
                     "apache2", "mailbomb", "processtable", "udpstorm"], "DoS"),
    **dict.fromkeys(["ipsweep", "nmap", "portsweep", "satan", "mscan", "saint"],
                    "Probe"),
    **dict.fromkeys(["ftp_write", "guess_passwd", "imap", "multihop", "phf", "spy",
                     "warezclient", "warezmaster", "named", "sendmail",
                     "snmpgetattack", "snmpguess", "worm", "xlock", "xsnoop",
                     "httptunnel"], "R2L"),
    **dict.fromkeys(["buffer_overflow", "loadmodule", "perl", "rootkit", "ps",
                     "sqlattack", "xterm"], "U2R"),
}

TASKS = {
    "binary": ["normal", "attack"],
    "multiclass": ["normal", "DoS", "Probe", "R2L", "U2R"],
}


def download(data_dir: str) -> None:
    """Fetch the train/test files into ``data_dir`` if they are missing."""
    os.makedirs(data_dir, exist_ok=True)
    for name in (TRAIN_FILE, TEST_FILE):
        path = os.path.join(data_dir, name)
        if not os.path.exists(path):
            print(f"downloading {name} ...")
            urllib.request.urlretrieve(DATA_URL.format(name=name), path)


def read_records(path: str) -> tuple[list[list[str]], list[str]]:
    """Return (feature rows as strings, raw attack labels)."""
    rows, labels = [], []
    with open(path, newline="") as f:
        for rec in csv.reader(f):
            if not rec:
                continue
            rows.append(rec[:41])
            labels.append(rec[41] if len(rec) > 41 else "")
    return rows, labels


def encode_labels(raw: list[str], task: str) -> np.ndarray:
    classes = TASKS[task]
    out = np.empty(len(raw), dtype=np.int64)
    for i, name in enumerate(raw):
        if name == "normal":
            out[i] = 0
        elif task == "binary":
            out[i] = 1
        else:
            if name not in ATTACK_CATEGORY:
                raise ValueError(f"unknown attack label: {name!r}")
            out[i] = classes.index(ATTACK_CATEGORY[name])
    return out


class Preprocessor:
    """One-hot encodes categoricals, log-scales heavy-tailed counts, standardises.

    All statistics are learned on the training set only, then reused for the
    test set and for inference, so no information leaks from test data.
    Categories never seen in training map to an all-zero one-hot block.
    """

    def __init__(self):
        self.categories: dict[str, list[str]] = {}
        self.log_cols: list[int] = []
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    @property
    def feature_names(self) -> list[str]:
        numeric = [f for f in FEATURES if f not in CATEGORICAL]
        onehot = [f"{c}={v}" for c in CATEGORICAL for v in self.categories[c]]
        return numeric + onehot

    def _split(self, rows):
        num_idx = [i for i, f in enumerate(FEATURES) if f not in CATEGORICAL]
        numeric = np.array([[float(r[i]) for i in num_idx] for r in rows])
        return numeric

    def fit(self, rows: list[list[str]]) -> "Preprocessor":
        for c in CATEGORICAL:
            i = FEATURES.index(c)
            self.categories[c] = sorted({r[i] for r in rows})
        numeric = self._split(rows)
        # log1p any column whose range is large (bytes, counts, durations)
        self.log_cols = [j for j in range(numeric.shape[1]) if numeric[:, j].max() > 1.0]
        numeric[:, self.log_cols] = np.log1p(numeric[:, self.log_cols])
        self.mean = numeric.mean(axis=0)
        std = numeric.std(axis=0)
        self.std = np.where(std > 0, std, 1.0)  # constant columns stay at 0
        return self

    def transform(self, rows: list[list[str]]) -> np.ndarray:
        numeric = self._split(rows)
        numeric[:, self.log_cols] = np.log1p(np.clip(numeric[:, self.log_cols], 0, None))
        numeric = (numeric - self.mean) / self.std
        blocks = [numeric]
        for c in CATEGORICAL:
            i = FEATURES.index(c)
            lookup = {v: k for k, v in enumerate(self.categories[c])}
            onehot = np.zeros((len(rows), len(lookup)))
            for r, rec in enumerate(rows):
                k = lookup.get(rec[i])
                if k is not None:
                    onehot[r, k] = 1.0
            blocks.append(onehot)
        return np.hstack(blocks)

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump({"categories": self.categories, "log_cols": self.log_cols,
                       "mean": self.mean.tolist(), "std": self.std.tolist()}, f)

    @classmethod
    def load(cls, path: str) -> "Preprocessor":
        with open(path) as f:
            d = json.load(f)
        p = cls()
        p.categories, p.log_cols = d["categories"], d["log_cols"]
        p.mean, p.std = np.array(d["mean"]), np.array(d["std"])
        return p
