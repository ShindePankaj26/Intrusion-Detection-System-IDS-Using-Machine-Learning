# ML-IDS — Machine Learning Intrusion Detection System

A full-stack IDS that uses ensemble machine learning to classify network traffic into five categories: **normal**, **DoS**, **Probe**, **R2L** (Remote-to-Local), and **U2R** (User-to-Root).

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                     Data Sources                        │
│  Synthetic Generator ─── OR ─── Scapy Live Capture      │
└───────────────────┬─────────────────────────────────────┘
                    │ feature dict
                    ▼
┌─────────────────────────────────────────────────────────┐
│                   IDS Engine                            │
│  StandardScaler → ML Model → LabelEncoder → Alert       │
└────────────┬──────────────────────────┬─────────────────┘
             │ REST API                 │ alert log
             ▼                         ▼
┌────────────────────┐      ┌──────────────────────┐
│   Flask Dashboard  │      │   File Logger         │
│   /api/stats       │      │   logs/ids.log        │
│   /api/alerts      │      └──────────────────────┘
│   /api/simulate    │
└────────────────────┘
```

---

## Project Structure

```
ids_project/
├── src/
│   ├── data_generator.py      # Synthetic NSL-KDD-style dataset
│   ├── trainer.py             # Train RandomForest / GBM / DT / LR
│   ├── ids_engine.py          # Core classifier + alert manager
│   ├── traffic_simulator.py   # Simulated live packet stream
│   ├── cli_ids.py             # CLI runner (no Flask needed)
│   └── dashboard.py           # Flask REST API + web server
├── models/                    # Saved after training
│   ├── ids_model.pkl
│   ├── scaler.pkl
│   ├── label_encoder.pkl
│   ├── features.pkl
│   └── training_summary.json
├── templates/
│   └── index.html             # Real-time dashboard
├── logs/
│   └── ids.log
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model
```bash
python src/trainer.py --samples 20000
```
Trains four classifiers, picks the best by F1-score, and saves artifacts to `models/`.

### 3a. Run with web dashboard
```bash
python src/dashboard.py
# Open http://localhost:5000
```

### 3b. Run in CLI mode (no browser needed)
```bash
python src/cli_ids.py --duration 60 --rps 5
```

---

## Features

| Feature | Detail |
|---|---|
| **4 Classifiers** | RandomForest, GradientBoosting, DecisionTree, LogisticRegression |
| **Auto model selection** | Best F1 model saved automatically |
| **5-class detection** | normal / dos / probe / r2l / u2r |
| **Real-time dashboard** | Live charts, alert table, inject attacks |
| **REST API** | `/api/stats`, `/api/alerts`, `/api/simulate-attack` |
| **Scapy integration stub** | Drop-in real packet capture |
| **Alert severity** | CRITICAL / HIGH / MEDIUM mapped per attack type |
| **File logging** | All events written to `logs/ids.log` |

---

## Attack Types Detected

| Attack | Severity | Description |
|---|---|---|
| **DoS** | CRITICAL | SYN floods, UDP floods, volume-based denial |
| **Probe** | MEDIUM | Port scans, host sweeps, OS fingerprinting |
| **R2L** | HIGH | Brute-force login, password guessing |
| **U2R** | HIGH | Privilege escalation, rootkit activity |
| **Normal** | INFO | Legitimate traffic |

---

## Live Packet Capture (Real Deployment)

Replace `TrafficSimulator` with Scapy:

```python
from scapy.all import sniff, IP

def extract_features(pkt) -> dict:
    # Map packet fields → feature dict
    return { "duration": 0, "src_bytes": len(pkt), ... }

def packet_callback(pkt):
    if pkt.haslayer(IP):
        feats = extract_features(pkt)
        engine.classify(feats, src_ip=pkt[IP].src, dst_ip=pkt[IP].dst)

sniff(iface="eth0", prn=packet_callback, store=False)
```

---

## Model Performance (typical results on 20k samples)

| Model | Accuracy | F1-Score | Train Time |
|---|---|---|---|
| RandomForest | ~97–99% | ~97–99% | ~3s |
| GradientBoosting | ~96–98% | ~96–98% | ~15s |
| DecisionTree | ~94–97% | ~94–97% | <1s |
| LogisticRegression | ~85–90% | ~84–89% | <1s |

---

## Extending with TensorFlow / Deep Learning

The project is structured so you can add a `NeuralIDSClassifier` that implements the same `.fit()` / `.predict()` / `.predict_proba()` interface as sklearn models, and drop it into `trainer.py`'s `CLASSIFIERS` dict.

```python
# Example LSTM-based classifier stub (TensorFlow)
class LSTMClassifier:
    def fit(self, X, y): ...
    def predict(self, X): ...
    def predict_proba(self, X): ...
```

---

## Skills Demonstrated

- Machine learning pipeline (preprocessing → training → evaluation → serialisation)
- Multi-class classification with imbalanced data
- Network traffic feature engineering (NSL-KDD features)
- Real-time anomaly detection architecture
- REST API design with Flask
- Live dashboard with Chart.js
- Wireshark / Scapy integration patterns
# ids_project
