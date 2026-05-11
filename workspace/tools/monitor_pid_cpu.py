#!/usr/bin/env python3
"""
Simple PID CPU monitor.

Usage:
  python tools/monitor_pid_cpu.py --pid 1234 --interval 0.1 --out cpu_log.csv

It samples the given PID and its children, writing timestamped CPU% and memory usage to CSV.
Requires: psutil
"""
import argparse
import csv
import time
import signal
import sys
from collections import defaultdict

try:
    import psutil
except Exception as e:
    print("psutil is required. Install with: pip install psutil")
    raise


def parse_args():
    p = argparse.ArgumentParser(description="Monitor a PID CPU% and children and log to CSV")
    p.add_argument("--pid", type=int, required=True, help="PID to monitor")
    p.add_argument("--interval", type=float, default=0.2, help="Sample interval seconds (default 0.2)")
    p.add_argument("--out", default="cpu_log.csv", help="Output CSV file")
    p.add_argument("--timeout-no-proc", type=int, default=5, help="Exit after N consecutive missing checks (default 5)")
    return p.parse_args()


def safe_children(proc):
    try:
        return proc.children(recursive=True)
    except Exception:
        return []


def main():
    args = parse_args()
    interval = float(args.interval)
    pid = args.pid

    try:
        proc = psutil.Process(pid)
    except psutil.NoSuchProcess:
        print(f"PID {pid} not found")
        sys.exit(2)

    # Open CSV and write header
    f = open(args.out, "w", newline="")
    writer = csv.writer(f)
    writer.writerow(["ts", "total_cpu_pct", "main_cpu_pct", "children_cpu_pct", "num_children", "rss_bytes", "vms_bytes"])
    f.flush()

    # Initialize cpu counters
    known = {}

    stop = False

    def _handle(sig, frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _handle)
    signal.signal(signal.SIGTERM, _handle)

    missing = 0

    # Warm up: call cpu_percent(None) for main and children
    def init_once():
        procs = [proc] + safe_children(proc)
        for p in procs:
            try:
                p.cpu_percent(None)
            except Exception:
                pass

    init_once()

    while not stop:
        try:
            # refresh children list
            try:
                children = safe_children(proc)
            except Exception:
                children = []

            procs = [proc] + children

            # sleep for interval while letting cpu_percent measure usage
            time.sleep(interval)

            main_cpu = 0.0
            children_cpu = 0.0
            rss = 0
            vms = 0

            for p in procs:
                try:
                    cpu = p.cpu_percent(None)
                    mem = p.memory_info()
                    rss += getattr(mem, "rss", 0)
                    vms += getattr(mem, "vms", 0)
                    if p.pid == proc.pid:
                        main_cpu = cpu
                    else:
                        children_cpu += cpu
                except psutil.NoSuchProcess:
                    continue
                except Exception:
                    continue

            total_cpu = main_cpu + children_cpu

            ts = time.time()
            writer.writerow([f"{ts:.6f}", f"{total_cpu:.3f}", f"{main_cpu:.3f}", f"{children_cpu:.3f}", len(children), rss, vms])
            f.flush()

            missing = 0

        except psutil.NoSuchProcess:
            missing += 1
            if missing >= args.timeout_no_proc:
                print(f"Process gone for {missing} checks; exiting")
                break
            time.sleep(interval)
        except KeyboardInterrupt:
            break
        except Exception as e:
            print("Monitor error:", e)
            time.sleep(interval)

    f.close()


if __name__ == "__main__":
    main()
