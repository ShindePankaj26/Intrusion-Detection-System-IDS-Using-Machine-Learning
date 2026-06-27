"""
cli_ids.py
----------
Command-line IDS runner — no Flask required.
Streams simulated traffic to the engine and prints a live summary every N seconds.

Usage:
    python src/cli_ids.py [--duration 60] [--rps 5]
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from ids_engine import IDSEngine
from traffic_simulator import TrafficSimulator

REFRESH = 5   # seconds between console updates


def _bar(value: int, total: int, width: int = 30) -> str:
    if total == 0:
        return "─" * width
    filled = int(width * value / total)
    return "█" * filled + "░" * (width - filled)


def _print_summary(engine: IDSEngine, elapsed: float) -> None:
    stats = engine.get_stats()
    total = stats["total"]
    alerts = stats["alerts"]
    by_type = stats["by_type"]
    by_sev  = stats["by_severity"]

    print(f"\n{'═'*60}")
    print(f"  IDS SUMMARY  |  Elapsed: {elapsed:.0f}s  |  Packets: {total}")
    print(f"{'═'*60}")
    print(f"  Alerts raised : {alerts}  ({alerts/max(total,1)*100:.1f}%)")
    print(f"\n  By Attack Type:")
    for atype, count in sorted(by_type.items(), key=lambda x: -x[1]):
        print(f"    {atype:<10} {_bar(count, alerts)}  {count}")
    print(f"\n  By Severity:")
    for sev, count in sorted(by_sev.items(), key=lambda x: -x[1]):
        print(f"    {sev:<10} {_bar(count, alerts)}  {count}")

    alerts_list = engine.get_alerts(limit=5)
    if alerts_list:
        print(f"\n  Recent Alerts:")
        for a in reversed(alerts_list):
            print(f"    [{a['severity']}] {a['attack_type'].upper():<8} "
                  f"{a['src_ip']} → {a['dst_ip']}  "
                  f"conf={a['confidence']*100:.1f}%")


def main():
    parser = argparse.ArgumentParser(description="CLI IDS Runner")
    parser.add_argument("--duration", type=int, default=60, help="Run duration in seconds")
    parser.add_argument("--rps",      type=float, default=5.0, help="Records per second")
    args = parser.parse_args()

    model_dir = Path(__file__).parent.parent / "models"
    if not (model_dir / "ids_model.pkl").exists():
        print("[!] No trained model found. Training now …")
        from trainer import train
        train(n_samples=20_000, output_dir=str(model_dir))

    engine    = IDSEngine(model_dir=model_dir)
    simulator = TrafficSimulator(engine, records_per_second=args.rps, burst_attacks=True)
    simulator.start()

    print(f"\n[*] Running IDS for {args.duration}s at {args.rps} packets/sec")
    print("    Press Ctrl+C to stop early\n")

    start = time.time()
    try:
        while True:
            elapsed = time.time() - start
            if elapsed >= args.duration:
                break
            time.sleep(REFRESH)
            _print_summary(engine, elapsed)
    except KeyboardInterrupt:
        print("\n[!] Stopped by user")

    simulator.stop()
    _print_summary(engine, time.time() - start)
    print("\n[+] Done.")


if __name__ == "__main__":
    main()
