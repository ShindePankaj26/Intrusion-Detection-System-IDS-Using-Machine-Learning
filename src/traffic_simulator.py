"""
traffic_simulator.py
--------------------
Simulates a live network packet stream feeding into the IDS engine.
Useful when Wireshark / live capture is not available.

In a real deployment, replace this with a Scapy packet sniffer that extracts
the same features from actual network packets.
"""

import random
import threading
import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from data_generator import (
    generate_dataset,
    get_feature_columns,
    PROTOCOLS,
)

# Fake IP pool
_PRIVATE_IPS = [f"192.168.1.{i}" for i in range(2, 30)]
_EXTERNAL_IPS = [f"203.0.113.{i}" for i in range(1, 50)]


def _random_ip(pool):
    return random.choice(pool)


def _protocol_name(encoded_val: int) -> str:
    # LabelEncoder sorts alphabetically: icmp=0, tcp=1, udp=2
    return ["icmp", "tcp", "udp"][encoded_val % 3]


class TrafficSimulator:
    """
    Generates synthetic network records at a configurable rate and feeds
    them to an IDSEngine instance.

    Parameters
    ----------
    engine      : IDSEngine
    records_per_second : float
        How many packets to classify per second.
    burst_attacks : bool
        If True, randomly injects burst attack patterns.
    """

    def __init__(self, engine, records_per_second: float = 5.0,
                 burst_attacks: bool = True):
        self.engine     = engine
        self.rps        = records_per_second
        self.burst      = burst_attacks
        self._stop      = threading.Event()
        self._thread    = None

        # Pre-generate a large pool of records and cycle through them
        print("[*] Pre-generating traffic pool …")
        df = generate_dataset(5_000)
        features = get_feature_columns()
        self._pool = [
            {
                "features":  dict(zip(features, row[features].values)),
                "label":     row["label"],
                "proto_raw": int(row["protocol_type"]),
            }
            for _, row in df.iterrows()
        ]
        print(f"[+] Pool ready: {len(self._pool)} records")

    def start(self):
        """Start background simulation thread."""
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        print("[*] Traffic simulation started")

    def stop(self):
        """Stop simulation thread."""
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        print("[*] Traffic simulation stopped")

    def _run(self):
        delay   = 1.0 / max(self.rps, 0.1)
        idx     = 0
        counter = 0

        while not self._stop.is_set():
            record   = self._pool[idx % len(self._pool)]
            idx     += 1
            counter += 1

            # Random burst: 10% chance every 50 packets
            if self.burst and counter % 50 == 0 and random.random() < 0.10:
                self._inject_burst()

            proto = _protocol_name(record["proto_raw"])
            src   = _random_ip(_EXTERNAL_IPS if record["label"] != "normal" else _PRIVATE_IPS)
            dst   = _random_ip(_PRIVATE_IPS)

            try:
                self.engine.classify(
                    feature_dict=record["features"],
                    src_ip=src,
                    dst_ip=dst,
                    protocol=proto,
                )
            except Exception as exc:
                print(f"[!] classify error: {exc}")

            time.sleep(delay)

    def _inject_burst(self):
        """Inject 20 rapid attack packets to simulate a burst."""
        burst_records = [r for r in self._pool if r["label"] in ("dos", "probe")]
        if not burst_records:
            return
        attacker = _random_ip(_EXTERNAL_IPS)
        target   = _random_ip(_PRIVATE_IPS)
        for _ in range(20):
            r = random.choice(burst_records)
            try:
                self.engine.classify(r["features"], src_ip=attacker,
                                     dst_ip=target, protocol="tcp")
            except Exception:
                pass


# ─── Wireshark / Scapy integration stub ──────────────────────────────────────
"""
To use REAL packets instead of simulation, install Scapy and swap in this code:

from scapy.all import sniff, IP, TCP, UDP

def extract_features(pkt) -> dict | None:
    '''Map a Scapy packet to the feature dict expected by IDSEngine.'''
    if not pkt.haslayer(IP):
        return None
    return {
        "duration":       0,
        "protocol_type":  {"tcp": 1, "udp": 2, "icmp": 0}.get(
                              pkt.proto if hasattr(pkt, "proto") else "tcp", 1),
        "src_bytes":      len(pkt),
        "dst_bytes":      0,
        # ... fill remaining 25 features from your flow tracker
    }

def start_live_capture(engine, iface="eth0"):
    def packet_callback(pkt):
        feats = extract_features(pkt)
        if feats:
            src = pkt[IP].src
            dst = pkt[IP].dst
            engine.classify(feats, src_ip=src, dst_ip=dst)
    sniff(iface=iface, prn=packet_callback, store=False)
"""
