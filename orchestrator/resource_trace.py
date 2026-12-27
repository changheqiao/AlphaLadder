"""Aggregate host and seat measurements from watchdog ticks without waiting for the broker or disk."""
from collections import Counter
from datetime import datetime, timezone
from queue import Queue, Full
import sys
from threading import Thread

import psutil

from qrbase.artifacts import json_bytes, write_json


class ResourceTrace:
    def __init__(self, directory, limits):
        self.directory = directory
        self.limits = limits
        self.errors = Counter()
        self.rows = Queue(maxsize=32)
        self.writer = Thread(target=self._write, name="qr-resource-trace", daemon=True)
        self.memory = None
        self.cpu_ready = False
        self.cpu_samples = 0
        self.cpu_sum = 0.0
        self.stats = dict(samples=0, interval_seconds=limits.interval, memory_metric=limits.memory_metric,
                          swap_window_seconds=limits.swap_window, cpu_peak_percent=None, min_available_fraction=None,
                          min_available_bytes=None, peak_swap_bytes=None, max_swap_growth_bytes=None,
                          max_active_agents=None, max_outstanding_jobs=None, jobs_unobserved=0, paused_samples=0,
                          peak_agent_bytes={})

    def start(self):
        try:
            self.writer.start()
        except RuntimeError:
            self.errors["start"] += 1

    def sample(self, broker, usage, available, swap, growth):
        try:
            if self.memory is None:
                self.memory = psutil.virtual_memory().total
            cpu = psutil.cpu_percent(interval=None)
            if not self.cpu_ready:
                # The first non-blocking read on this thread establishes a baseline.
                cpu = None
                self.cpu_ready = True
            jobs = None
            if broker.lock.acquire(blocking=False):
                try:
                    jobs = len(broker.outstanding())
                finally:
                    broker.lock.release()
            self.rows.put_nowait(dict(time=datetime.now(timezone.utc).isoformat(), round=broker.round,
                                      cpu_percent=cpu, available_fraction=available,
                                      available_bytes=round(available * self.memory), swap_bytes=swap,
                                      swap_growth_bytes=growth, active_agents=len(broker.sessions),
                                      agent_bytes={seat: total for seat, (total, _) in usage.items()},
                                      outstanding_jobs=jobs, paused=bool(broker.paused)))
        except Full:
            self.errors["queue_full"] += 1
        except Exception:
            self.errors["sample"] += 1

    def _observe(self, row):
        stats = self.stats
        stats["samples"] += 1
        stats["paused_samples"] += int(row["paused"])
        stats["jobs_unobserved"] += int(row["outstanding_jobs"] is None)
        if row["cpu_percent"] is not None:
            self.cpu_sum += row["cpu_percent"]
            self.cpu_samples += 1
        for name, column, reduce in (
            ("cpu_peak_percent", "cpu_percent", max), ("min_available_fraction", "available_fraction", min),
            ("min_available_bytes", "available_bytes", min), ("peak_swap_bytes", "swap_bytes", max),
            ("max_swap_growth_bytes", "swap_growth_bytes", max), ("max_active_agents", "active_agents", max),
            ("max_outstanding_jobs", "outstanding_jobs", max),
        ):
            value = row[column]
            if value is not None:
                stats[name] = value if stats[name] is None else reduce(stats[name], value)
        for agent, used in row["agent_bytes"].items():
            peaks = stats["peak_agent_bytes"]
            peaks[agent] = max(peaks.get(agent, 0), used)

    def _write(self):
        try:
            with (self.directory / "resources.jsonl").open("xb") as stream:
                while (row := self.rows.get()) is not None:
                    stream.write(json_bytes(row) + b"\n")
                    stream.flush()
                    self._observe(row)
        except Exception:
            self.errors["write"] += 1

    def close(self):
        # Only wait after the watchdog has finished. Never fail a trial for telemetry.
        try:
            if self.writer.is_alive():
                self.rows.put(None, timeout=1)
                self.writer.join(timeout=2)
                if self.writer.is_alive():
                    raise TimeoutError
            mean = self.cpu_sum / self.cpu_samples if self.cpu_samples else None
            summary = dict(self.stats, cpu_mean_percent=mean, cpu_samples=self.cpu_samples,
                           errors=dict(self.errors), error_count=sum(self.errors.values()))
            write_json(self.directory / "resource-summary.json", summary)
        except Exception as exc:
            print(f"Resource trace summary unavailable ({type(exc).__name__})", file=sys.stderr)
