"""
data_generator.py
-----------------
Generates synthetic network traffic data mimicking the NSL-KDD dataset structure.
Used for training and testing when live capture isn't available.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Reproducibility
SEED = 42
np.random.seed(SEED)

# ─── Feature definitions ─────────────────────────────────────────────────────
PROTOCOLS     = ["tcp", "udp", "icmp"]
SERVICES      = ["http", "ftp", "ssh", "smtp", "dns", "telnet", "https", "pop3", "imap"]
FLAGS         = ["SF", "S0", "REJ", "RSTO", "SH", "RSTR", "S1", "S2", "S3", "OTH"]
ATTACK_TYPES  = ["normal", "dos", "probe", "r2l", "u2r"]

# ─── Attack profile helpers ───────────────────────────────────────────────────

def _normal_sample() -> dict:
    return {
        "duration":          np.random.exponential(5),
        "protocol_type":     np.random.choice(PROTOCOLS, p=[0.6, 0.3, 0.1]),
        "service":           np.random.choice(SERVICES),
        "flag":              np.random.choice(FLAGS, p=[0.8, 0.05, 0.03, 0.03, 0.02,
                                                        0.02, 0.02, 0.01, 0.01, 0.01]),
        "src_bytes":         np.random.randint(100, 50_000),
        "dst_bytes":         np.random.randint(100, 50_000),
        "land":              0,
        "wrong_fragment":    np.random.randint(0, 2),
        "urgent":            0,
        "hot":               np.random.randint(0, 10),
        "num_failed_logins": 0,
        "logged_in":         np.random.choice([0, 1], p=[0.3, 0.7]),
        "num_compromised":   0,
        "root_shell":        0,
        "su_attempted":      0,
        "num_root":          0,
        "num_file_creations":np.random.randint(0, 5),
        "num_shells":        0,
        "num_access_files":  np.random.randint(0, 3),
        "count":             np.random.randint(1, 50),
        "srv_count":         np.random.randint(1, 50),
        "serror_rate":       np.random.uniform(0, 0.1),
        "srv_serror_rate":   np.random.uniform(0, 0.1),
        "rerror_rate":       np.random.uniform(0, 0.1),
        "srv_rerror_rate":   np.random.uniform(0, 0.1),
        "same_srv_rate":     np.random.uniform(0.7, 1.0),
        "diff_srv_rate":     np.random.uniform(0, 0.3),
        "srv_diff_host_rate":np.random.uniform(0, 0.2),
        "dst_host_count":    np.random.randint(1, 255),
        "dst_host_srv_count":np.random.randint(1, 255),
        "label":             "normal",
    }

def _dos_sample() -> dict:
    s = _normal_sample()
    s.update({
        "duration":        np.random.uniform(0, 1),
        "src_bytes":       np.random.randint(0, 1000),
        "dst_bytes":       0,
        "flag":            np.random.choice(["S0", "REJ", "SF"], p=[0.6, 0.3, 0.1]),
        "count":           np.random.randint(200, 512),
        "srv_count":       np.random.randint(200, 512),
        "serror_rate":     np.random.uniform(0.8, 1.0),
        "srv_serror_rate": np.random.uniform(0.8, 1.0),
        "same_srv_rate":   np.random.uniform(0.8, 1.0),
        "diff_srv_rate":   np.random.uniform(0, 0.1),
        "label":           "dos",
    })
    return s

def _probe_sample() -> dict:
    s = _normal_sample()
    s.update({
        "duration":          np.random.uniform(0, 3),
        "src_bytes":         np.random.randint(0, 5_000),
        "dst_bytes":         np.random.randint(0, 5_000),
        "flag":              np.random.choice(["SF", "S0", "REJ"], p=[0.5, 0.3, 0.2]),
        "count":             np.random.randint(1, 30),
        "srv_count":         np.random.randint(1, 30),
        "same_srv_rate":     np.random.uniform(0, 0.5),
        "diff_srv_rate":     np.random.uniform(0.5, 1.0),
        "dst_host_count":    np.random.randint(200, 255),
        "dst_host_srv_count":np.random.randint(1, 50),
        "label":             "probe",
    })
    return s

def _r2l_sample() -> dict:
    s = _normal_sample()
    s.update({
        "duration":          np.random.exponential(20),
        "num_failed_logins": np.random.randint(1, 10),
        "logged_in":         0,
        "src_bytes":         np.random.randint(500, 10_000),
        "dst_bytes":         np.random.randint(100, 5_000),
        "label":             "r2l",
    })
    return s

def _u2r_sample() -> dict:
    s = _normal_sample()
    s.update({
        "root_shell":        1,
        "su_attempted":      np.random.choice([0, 1], p=[0.3, 0.7]),
        "num_root":          np.random.randint(1, 20),
        "num_shells":        np.random.randint(1, 5),
        "num_compromised":   np.random.randint(1, 10),
        "logged_in":         1,
        "label":             "u2r",
    })
    return s

_GENERATORS = {
    "normal": _normal_sample,
    "dos":    _dos_sample,
    "probe":  _probe_sample,
    "r2l":    _r2l_sample,
    "u2r":    _u2r_sample,
}

# Distribution: roughly mirrors NSL-KDD imbalance
_WEIGHTS = [0.50, 0.25, 0.12, 0.09, 0.04]

# ─── Public API ──────────────────────────────────────────────────────────────

def generate_dataset(n_samples: int = 20_000) -> pd.DataFrame:
    """Return a DataFrame of synthetic network-traffic records."""
    labels  = np.random.choice(ATTACK_TYPES, size=n_samples, p=_WEIGHTS)
    records = [_GENERATORS[lbl]() for lbl in labels]
    df      = pd.DataFrame(records)

    # Encode categoricals
    for col in ["protocol_type", "service", "flag"]:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))

    return df


def get_feature_columns() -> list[str]:
    """Return ordered list of feature columns (excludes 'label')."""
    sample = pd.DataFrame([_normal_sample()])
    return [c for c in sample.columns if c != "label"]


if __name__ == "__main__":
    df = generate_dataset(1_000)
    print(f"Generated {len(df)} samples")
    print(df["label"].value_counts())
    print(df.head(3))
