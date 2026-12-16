"""Subprocess for factor code. Only the broker-side runner opens the market store."""
import contextlib
import json
import math
import os
import sys

import numpy as np

from qrbase.artifacts import json_bytes
from qrbase.dayview import DayView


def main():
    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer

    def send(data):
        stdout.write(json_bytes(data) + b"\n")
        stdout.flush()

    def request(query, lookback):
        if query != "today" and (type(lookback) is not int or lookback < 1):
            raise ValueError("lookback_days must be a positive integer")
        send({"request": query, "lookback": lookback})
        while True:
            header = json.loads(stdin.readline())
            if header.get("end"):
                break
            data = stdin.read(header["bytes"])
            array = np.frombuffer(data, dtype=header["dtype"]).reshape(header["shape"])
            yield header["date"], header["tickers"], array

    # Keep protocol output separate even if a factor prints diagnostics.
    with contextlib.redirect_stdout(sys.stderr):
        try:
            first = json.loads(stdin.readline())
            if "probe" in first:
                readable = []
                for path in first["probe"]:
                    try:
                        fd = os.open(path, os.O_RDONLY)
                    except PermissionError:
                        continue
                    except FileNotFoundError:
                        continue
                    os.close(fd)
                    readable.append(path)
                send({"readable": readable})
                return 0
            code = compile(first["source"], "<submitted-factor>", "exec")
            send({"ready": True})
            for line in stdin:
                section = json.loads(line)
                namespace = {}
                exec(code, namespace)
                factor = namespace.get("factor")
                if not callable(factor):
                    raise TypeError("factor must be callable")
                values = factor(DayView(section, request))
                if not isinstance(values, dict):
                    raise TypeError("factor(day) must return a dict")
                if set(values) - set(section["tickers"]):
                    raise ValueError("Factor returned tickers outside the day's universe")
                result = {}
                for ticker, value in values.items():
                    number = float(value)
                    if math.isinf(number):
                        raise ValueError("Factor values cannot be infinite")
                    if not math.isnan(number):
                        result[ticker] = number
                send({"values": result})
        except Exception as exc:
            send({"error": f"{type(exc).__name__}: {str(exc)[:300]}"})
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
