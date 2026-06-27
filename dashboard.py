"""
dashboard.py
------------
Flask web server exposing:
  • REST API  →  /api/alerts, /api/stats, /api/recent, /api/reset
  • Dashboard  →  / (served from templates/index.html)

Run:
    python src/dashboard.py
"""

import json
import os
import sys
import threading
from pathlib import Path

from flask import Flask, jsonify, render_template, request

sys.path.insert(0, str(Path(__file__).parent))
from ids_engine import IDSEngine
from traffic_simulator import TrafficSimulator

# ─── Flask app ────────────────────────────────────────────────────────────────
app = Flask(
    __name__,
    template_folder=str(Path(__file__).parent.parent / "templates"),
    static_folder=str(Path(__file__).parent.parent / "static"),
)

# Globals (set up in main)
_engine: IDSEngine | None = None
_simulator: TrafficSimulator | None = None


# ─── Routes ──────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/alerts")
def api_alerts():
    limit = int(request.args.get("limit", 50))
    return jsonify(_engine.get_alerts(limit=limit))


@app.route("/api/recent")
def api_recent():
    limit = int(request.args.get("limit", 50))
    return jsonify(_engine.get_all_recent(limit=limit))


@app.route("/api/stats")
def api_stats():
    return jsonify(_engine.get_stats())


@app.route("/api/reset", methods=["POST"])
def api_reset():
    _engine.reset()
    return jsonify({"status": "ok"})


@app.route("/api/model-info")
def api_model_info():
    model_dir = Path(__file__).parent.parent / "models"
    summary_path = model_dir / "training_summary.json"
    if summary_path.exists():
        with open(summary_path) as f:
            return jsonify(json.load(f))
    return jsonify({"error": "No training summary found"}), 404


@app.route("/api/simulate-attack", methods=["POST"])
def api_simulate_attack():
    """Manually inject a specific attack type for demo purposes."""
    body = request.get_json(silent=True) or {}
    attack = body.get("type", "dos")
    count  = min(int(body.get("count", 5)), 50)

    from data_generator import (
        _dos_sample, _probe_sample, _r2l_sample,
        _u2r_sample, get_feature_columns, PROTOCOLS
    )
    import random
    from sklearn.preprocessing import LabelEncoder

    generators = {
        "dos":   _dos_sample,
        "probe": _probe_sample,
        "r2l":   _r2l_sample,
        "u2r":   _u2r_sample,
    }
    gen = generators.get(attack, _dos_sample)
    features = get_feature_columns()

    # Encode categorical columns the same way trainer does
    protos   = sorted(["tcp", "udp", "icmp"])       # LabelEncoder alphabetical
    services = sorted(["dns","ftp","http","https","imap","pop3","smtp","ssh","telnet"])
    flags    = sorted(["OTH","REJ","RSTO","RSTR","S0","S1","S2","S3","SF","SH"])

    alerts = []
    for _ in range(count):
        raw = gen()
        # Encode same as trainer
        raw["protocol_type"] = protos.index(raw["protocol_type"]) \
            if raw["protocol_type"] in protos else 1
        raw["service"] = services.index(raw["service"]) \
            if raw["service"] in services else 2
        raw["flag"] = flags.index(raw["flag"]) \
            if raw["flag"] in flags else 8

        fdict = {f: raw.get(f, 0) for f in features}
        a = _engine.classify(fdict, src_ip="10.0.0.99",
                              dst_ip="192.168.1.1", protocol="tcp")
        alerts.append(a.to_dict())

    return jsonify({"injected": len(alerts), "alerts": alerts})


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    global _engine, _simulator

    model_dir = Path(__file__).parent.parent / "models"
    if not (model_dir / "ids_model.pkl").exists():
        print("[!] No trained model found. Training now …")
        from trainer import train
        train(n_samples=20_000, output_dir=str(model_dir))

    _engine    = IDSEngine(model_dir=model_dir)
    _simulator = TrafficSimulator(_engine, records_per_second=4.0, burst_attacks=True)
    _simulator.start()

    print("\n[+] Dashboard running at  http://127.0.0.1:5000\n")
    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
