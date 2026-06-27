"""
ids_engine.py
-------------
Core IDS engine:
  • Loads trained ML model, scaler, and label encoder.
  • Accepts pre-extracted feature dicts (from live capture or simulation).
  • Classifies each record and raises alerts for non-normal traffic.
  • Maintains an in-memory alert log (thread-safe).
"""

import json
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional

import joblib
import numpy as np

# ─── Config ──────────────────────────────────────────────────────────────────
MODEL_DIR   = Path(__file__).parent.parent / "models"
MAX_ALERTS  = 1000          # rolling window size
LOG_FILE    = Path(__file__).parent.parent / "logs" / "ids.log"
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

# Alert severity thresholds (confidence-based)
SEVERITY = {
    "dos":   "CRITICAL",
    "u2r":   "HIGH",
    "r2l":   "HIGH",
    "probe": "MEDIUM",
    "normal":"INFO",
}

# ─── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("IDS")

# ─── Data structures ─────────────────────────────────────────────────────────

@dataclass
class Alert:
    timestamp:   str
    src_ip:      str
    dst_ip:      str
    protocol:    str
    attack_type: str
    severity:    str
    confidence:  float
    features:    dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


# ─── Engine ──────────────────────────────────────────────────────────────────

class IDSEngine:
    """
    Loads a trained ML model and classifies incoming network records.

    Parameters
    ----------
    model_dir : str or Path
        Directory containing ids_model.pkl, scaler.pkl,
        label_encoder.pkl, and features.pkl.
    alert_callback : callable, optional
        Called with each Alert object when an intrusion is detected.
    """

    def __init__(self, model_dir=MODEL_DIR, alert_callback=None):
        self._lock           = threading.Lock()
        self.alert_log       = deque(maxlen=MAX_ALERTS)
        self.alert_callback  = alert_callback
        self._stats          = {
            "total": 0, "alerts": 0,
            "by_type": {}, "by_severity": {},
        }

        self._load_artifacts(Path(model_dir))
        logger.info("IDS Engine initialised — model: %s", model_dir)

    # ── Artifact loading ──────────────────────────────────────────────────

    def _load_artifacts(self, model_dir: Path) -> None:
        required = ["ids_model.pkl", "scaler.pkl", "label_encoder.pkl", "features.pkl"]
        missing  = [f for f in required if not (model_dir / f).exists()]
        if missing:
            raise FileNotFoundError(
                f"Missing model artifacts in {model_dir}: {missing}\n"
                "Run `python src/trainer.py` first."
            )
        self.model   = joblib.load(model_dir / "ids_model.pkl")
        self.scaler  = joblib.load(model_dir / "scaler.pkl")
        self.le      = joblib.load(model_dir / "label_encoder.pkl")
        self.features = joblib.load(model_dir / "features.pkl")
        logger.info("Loaded artifacts: %s", [f for f in required])

    # ── Classification ────────────────────────────────────────────────────

    def classify(
        self,
        feature_dict: dict,
        src_ip: str = "0.0.0.0",
        dst_ip: str = "0.0.0.0",
        protocol: str = "tcp",
    ) -> Alert:
        """
        Classify a single network record.

        Parameters
        ----------
        feature_dict : dict
            Keys matching the feature list from training.
        src_ip, dst_ip, protocol : str
            Metadata for alert reporting.

        Returns
        -------
        Alert
        """
        # Build feature vector
        vec = np.array([[feature_dict.get(f, 0) for f in self.features]])
        vec_scaled = self.scaler.transform(vec)

        pred_idx   = self.model.predict(vec_scaled)[0]
        proba      = self.model.predict_proba(vec_scaled)[0]
        confidence = float(proba[pred_idx])

        attack_type = self.le.inverse_transform([pred_idx])[0]
        severity    = SEVERITY.get(attack_type, "INFO")

        alert = Alert(
            timestamp   = datetime.now().isoformat(),
            src_ip      = src_ip,
            dst_ip      = dst_ip,
            protocol    = protocol,
            attack_type = attack_type,
            severity    = severity,
            confidence  = round(confidence, 4),
            features    = {k: feature_dict.get(k) for k in self.features[:8]},  # top 8 only
        )

        self._record(alert)
        return alert

    # ── Internal helpers ──────────────────────────────────────────────────

    def _record(self, alert: Alert) -> None:
        with self._lock:
            self.alert_log.append(alert)
            self._stats["total"] += 1
            if alert.attack_type != "normal":
                self._stats["alerts"] += 1
                self._stats["by_type"][alert.attack_type] = \
                    self._stats["by_type"].get(alert.attack_type, 0) + 1
                self._stats["by_severity"][alert.severity] = \
                    self._stats["by_severity"].get(alert.severity, 0) + 1

                logger.warning(
                    "[%s] %s detected | %s → %s | confidence=%.2f",
                    alert.severity, alert.attack_type.upper(),
                    alert.src_ip, alert.dst_ip, alert.confidence,
                )
                if self.alert_callback:
                    self.alert_callback(alert)
            else:
                logger.debug("Normal traffic | %s → %s", alert.src_ip, alert.dst_ip)

    # ── Public helpers ────────────────────────────────────────────────────

    def get_alerts(self, limit: int = 50) -> list[dict]:
        with self._lock:
            alerts = list(self.alert_log)
        attacks = [a.to_dict() for a in alerts if a.attack_type != "normal"]
        return attacks[-limit:]

    def get_all_recent(self, limit: int = 50) -> list[dict]:
        with self._lock:
            alerts = list(self.alert_log)
        return [a.to_dict() for a in alerts[-limit:]]

    def get_stats(self) -> dict:
        with self._lock:
            return dict(self._stats)

    def reset(self) -> None:
        with self._lock:
            self.alert_log.clear()
            self._stats = {
                "total": 0, "alerts": 0,
                "by_type": {}, "by_severity": {},
            }
        logger.info("IDS Engine reset.")
