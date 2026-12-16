"""The broker's append-only audit and replay."""
from datetime import datetime, timezone
import json
from pathlib import Path

from qrbase.artifacts import json_bytes


def read_events(path):
    with Path(path).open() as stream:
        for number, line in enumerate(stream, start=1):
            event = json.loads(line)
            if event["seq"] != number:
                raise ValueError(f"Invalid event sequence at line {number}")
            yield event


class Events:
    def __init__(self, directory):
        self.path = directory / "events.jsonl"
        self.path.touch(exist_ok=False)
        self.seq = 0

    def log(self, event_type, **fields):
        event = {
            "seq": self.seq + 1, "time": datetime.now(timezone.utc).isoformat(),
            "type": event_type, **fields,
        }
        with self.path.open("ab") as stream:
            stream.write(json_bytes(event) + b"\n")
        self.seq += 1


def replay(path):
    library, board, selection = {}, [], None
    for event in read_events(path):
        if event["type"] == "round_closed":
            library.update((entry["id"], entry) for entry in event["factors"])
            board.extend(event["posts"])
        elif event["type"] == "final_set":
            if selection is not None:
                raise ValueError("Multiple final sets in replay")
            selection = event["factor_ids"]
    return {"library": library, "board": board, "final_set": selection}
