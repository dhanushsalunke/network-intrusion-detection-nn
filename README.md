# Network Intrusion Detection with a Neural Network Built from Scratch

A neural network that classifies network connections as **normal traffic** or an **attack**
(DoS, Probe, R2L, U2R). It is trained on the public **NSL-KDD** benchmark dataset.

The whole model is implemented in **NumPy only**, with no PyTorch, TensorFlow or scikit-learn:
dense layers, ReLU, dropout, softmax cross-entropy with class weights, backpropagation, the Adam
optimiser, early stopping, model save/load, and all evaluation metrics.
The backpropagation code is verified against numerical gradients in the unit tests.

## Results (official NSL-KDD `KDDTest+` set, 22,544 connections)

| Task | Model | Params | Test accuracy | Macro-F1 | Attack detection rate | False-alarm rate |
|---|---|---:|---:|---:|---:|---:|
| Binary (normal / attack) | Logistic regression baseline | 246 | 74.5% | 0.744 | 61.1% | 7.7% |
| Binary (normal / attack) | **MLP 122→128→64→2** | 24,130 | **76.4%** | **0.763** | **63.3%** | **6.3%** |
| 5-class | Logistic regression baseline | 615 | 76.0% | 0.617 | 65.4% | 7.8% |
| 5-class | **MLP 122→128→64→5** | 24,325 | **76.3%** | **0.637** | 63.6% | **4.1%** |

Validation accuracy (held-out 10% of the training file) is **99.5–99.7%**. The drop on `KDDTest+`
is expected. That test set was designed to be harder: it contains **17 attack types that never
appear in training** (e.g. `mscan`, `apache2`, `snmpguess`). Most of the errors are R2L attacks
that look like normal logins at the connection level (see the confusion matrix below).
Published results on this split are usually in the 75–82% range for similar models.

![confusion matrix](results/multiclass_confusion_matrix.png)
![training curve](results/binary_training_curve.png)

## How it works

```
raw CSV (41 features) ──► Preprocessor ──► 122-dim vector ──► MLP ──► softmax ──► class
                          • one-hot: protocol, service, flag (unseen values -> zeros)
                          • log1p on heavy-tailed counts (bytes, durations)
                          • standardise with training-set mean/std only (no test leakage)
```

| File | What it does |
|---|---|
| `nids/nn.py` | Layers, loss, Adam optimiser, training loop with early stopping, save/load |
| `nids/data.py` | Dataset download/parsing, attack-to-category mapping, preprocessing |
| `nids/metrics.py` | Confusion matrix, precision/recall/F1, detection & false-alarm rate |
| `train.py` | Trains the baseline and the MLP, evaluates on the test set, writes `results/` and `models/` |
| `predict.py` | Loads a saved model and classifies new connection records |
| `tests/` | Gradient check, XOR non-linearity test, save/load, preprocessing, metrics |

Design choices:
- **Class weighting** (square-root inverse frequency): U2R has only 44 training examples versus
  60k normal ones. Without weighting, the network ignores it.
- **Dropout 0.2 + L2 weight decay + early stopping** on validation loss, restoring the best weights.
- **Logistic regression baseline** uses the same code (an `MLP` with no hidden layers), so the
  comparison isolates the effect of the hidden layers.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q                      # 7 tests
python train.py --task binary            # downloads NSL-KDD into data/ on first run
python train.py --task multiclass
python predict.py --task multiclass data/KDDTest+.txt --limit 10
```

Each training run takes under a minute on a laptop CPU. Trained models are included in `models/`.

## Possible next steps
- Feature-group ablation (content vs. traffic features) to explain the R2L errors
- Evaluate on a newer dataset such as CIC-IDS2017
- Export the trained weights to a lightweight inference service

## Dataset
NSL-KDD, Canadian Institute for Cybersecurity, University of New Brunswick
(Tavallaee et al., *A Detailed Analysis of the KDD CUP 99 Data Set*, 2009). Not redistributed here;
`train.py` downloads it automatically.
