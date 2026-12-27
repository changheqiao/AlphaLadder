"""Additional shared admission limit for the one-off Lab comparison."""
from threading import Condition

from orchestrator.events import read_events
from orchestrator.scheduler import GOOD_STATUSES
from qrbase.artifacts import write_json


# In addition to the native last-response reserve. Never shown as spendable work.
BUFFER = 500_000


class Envelope:
    def __init__(self, limit, path):
        if type(limit) is not int or limit <= 0 or path.exists():
            raise ValueError("Invalid or already used envelope")
        self.limit, self.path = limit, path
        self.lock = Condition()
        self.spent = 0
        self.active = {}
        self.stopped = False
        self.history = []

    def _record(self, row):
        self.history.append(row)
        write_json(self.path, dict(limit=self.limit, history=self.history))

    def reserve(self, hard):
        with self.lock:
            try:
                if type(hard) is not int or hard <= 0:
                    raise ValueError("Missing session ceiling")
                while not self.stopped:
                    if self.spent + sum(self.active.values()) + hard + BUFFER <= self.limit:
                        key = len(self.history)
                        self.active[key] = hard + BUFFER
                        self._record(dict(reserve=key, hard=hard))
                        return key
                    if not self.active:
                        raise ValueError("Insufficient combined budget for another full session")
                    self.lock.wait()
                raise ValueError("Budget admission stopped")
            except BaseException:
                self.stop()
                raise

    def stop(self):
        with self.lock:
            # Keep unknown charges reserved, including on failed disk writes.
            self.stopped = True
            self.lock.notify_all()

    def settle(self, key, result):
        with self.lock:
            try:
                charge = result.tokens.get("charged_tokens")
                if (key not in self.active or type(charge) is not int
                        or not 0 < charge <= self.active[key] - BUFFER
                        or result.status not in GOOD_STATUSES | {"timeout"}):
                    raise ValueError("Missing, unsuccessful or over-limit session receipt")
                self._record(dict(settle=key, session=result.transcript.parent.name, charge=charge))
                self.spent += charge
                del self.active[key]
                self.lock.notify_all()
            except BaseException:
                self.stop()
                raise


class MeteredSessions:
    """Cover every phase and continuation before any agent or broker work."""

    def _session(self, *args, **kwargs):
        key = self.envelope.reserve(kwargs.get("token_budget"))
        try:
            result = super()._session(*args, **kwargs)
            self.envelope.settle(key, result)
            return result
        except BaseException:
            self.envelope.stop()
            raise


def reconcile(record, limit, events, spend):
    """Recompute peak liabilities and match every settlement to a native receipt."""
    active, paid = {}, {}
    total = peak = 0
    if record["limit"] != limit:
        raise ValueError("Envelope differs from approved limit")
    for index, row in enumerate(record["history"]):
        if "reserve" in row:
            if row["reserve"] != index or type(row["hard"]) is not int or row["hard"] <= 0:
                raise ValueError("Invalid reservation")
            active[index] = row["hard"]
            peak = max(peak, total + sum(active.values()) + len(active) * BUFFER)
            if peak > limit:
                raise ValueError("Combined budget exceeded")
        else:
            name, charge = row["session"], row["charge"]
            if name in paid or type(charge) is not int or not 0 < charge <= active.pop(row["settle"], 0):
                raise ValueError("Invalid settlement")
            paid[name] = charge
            total += charge
    receipts = [(e["session"], e["tokens"]["charged_tokens"]) for e in read_events(events)
                if e["type"] == "session_ended"]
    if (active or not paid or paid != dict(receipts) or len(paid) != len(receipts)
            or len(paid) != spend["sessions"] or total != spend["charged_tokens"]):
        raise ValueError("Incomplete or mismatched budget receipts")
    return peak
