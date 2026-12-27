"""Resource guard for a trial: agent memory, host memory pressure and workdir size.

The host rebooted during an 8-agent trial after swap grew to 8 GiB; agents' own analysis scripts had
mapped and copied the minute data. macOS has no cgroups, so the guard samples instead:

- each agent session's process tree (registered by the adapter when it starts the CLI), by the memory
  each process holds for itself: on macOS its phys_footprint, elsewhere USS. Clean pages of the
  read-only data mapping are shared by every process that reads the store and are not counted; a copy
  of the data is. A process whose own memory cannot be read counts toward no agent limit (it is
  logged once), never by RSS: RSS counts the whole mapping in every script that reads it. Above the
  soft limit it logs once; above the hard limit it kills the largest process in the tree, never the
  CLI itself, so the session goes on and the agent sees its command fail;
- the host: when available memory falls below `pause_below` of RAM, or swap grows fast, scoring
  pauses (tools answer "busy") and no new session starts; below `kill_below` the largest agent
  process anywhere is killed. Scoring resumes after `resume_above` has held for `resume_after` s;
- each agent's workdir: above `workdir_warn` it logs; above `workdir_hard` the agent's scoring
  requests are refused with a message naming the size, until it deletes files.

Every action is an event (`guard_hit`, `host_pause`, `host_resume`) in the trial log.
"""
import ctypes
import ctypes.util
from dataclasses import dataclass, field
import os
from pathlib import Path
import signal
import sys
import threading
import time

import psutil

from orchestrator.adapter import DispatchError

GIB = 1 << 30
HOST_PRESSURE = "host_pressure"


class _RUsageInfoV0(ctypes.Structure):
    """struct rusage_info_v0 of <sys/resource.h>."""
    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [(name, ctypes.c_uint64) for name in (
        "ri_user_time", "ri_system_time", "ri_pkg_idle_wkups", "ri_interrupt_wkups", "ri_pageins",
        "ri_wired_size", "ri_resident_size", "ri_phys_footprint", "ri_proc_start_abstime",
        "ri_proc_exit_abstime")]


def _footprint_reader():
    """macOS phys_footprint by proc_pid_rusage, which any process of the same user may read. psutil's
    USS needs the process's task port, which macOS gives only to root or a debugger, so there it
    is refused for every agent process."""
    if sys.platform != "darwin":
        return None
    try:
        call = ctypes.CDLL(ctypes.util.find_library("proc") or "/usr/lib/libproc.dylib").proc_pid_rusage
    except (OSError, AttributeError):
        return None
    call.argtypes, call.restype = (ctypes.c_int, ctypes.c_int, ctypes.c_void_p), ctypes.c_int

    def footprint(pid):
        info = _RUsageInfoV0()
        return info.ri_phys_footprint if call(pid, 0, ctypes.byref(info)) == 0 else None   # 0: V0
    return footprint


FOOTPRINT = _footprint_reader()
MEMORY_METRIC = "phys_footprint" if FOOTPRINT else "uss"


class HostPressure(DispatchError):
    """Scoring stayed paused for host memory longer than `max_pause`: the cell is an infrastructure
    failure, which the sweep's circuit breaker may rerun."""


@dataclass(frozen=True)
class Limits:
    agent_soft: int = 2 * GIB
    agent_hard: int = 4 * GIB
    pause_below: float = 0.15       # share of RAM available
    kill_below: float = 0.07
    resume_above: float = 0.25
    resume_after: float = 60
    swap_growth: int = 1 * GIB      # within `swap_window` seconds
    swap_window: float = 600
    workdir_warn: int = 2 * GIB
    workdir_hard: int = 5 * GIB
    interval: float = 2.0
    workdir_interval: float = 30.0
    max_pause: float = 1800         # a pause longer than this ends the cell (host_pressure)
    # How agent memory is measured; recorded with the limits (and so in infrastructure_id), not set.
    memory_metric: str = field(default=MEMORY_METRIC, init=False)

    def as_dict(self):
        return {key: getattr(self, key) for key in self.__dataclass_fields__}


UNMEASURED = set()   # pids whose own memory could not be read; they count toward no agent limit


def private_bytes(process):
    """Memory a process holds for itself, or None when it cannot be read."""
    if FOOTPRINT is not None:
        used = FOOTPRINT(process.pid)
        if used is not None:
            return used
    try:
        return process.memory_full_info().uss
    except (psutil.AccessDenied, AttributeError):
        return None


def tree_usage(root_pid):
    """(total private bytes, [(bytes, pid)] of descendants) of a process tree. A process whose own
    memory cannot be read is left out of both and noted in UNMEASURED."""
    try:
        root = psutil.Process(root_pid)
        members = [root, *root.children(recursive=True)]
    except psutil.Error:
        return 0, []
    total, descendants = 0, []
    for member in members:
        try:
            used = private_bytes(member)
        except psutil.Error:
            continue
        if used is None:
            UNMEASURED.add(member.pid)
            continue
        total += used
        if member.pid != root_pid:
            descendants.append((used, member.pid))
    return total, descendants


def host_state():
    memory = psutil.virtual_memory()
    return memory.available / memory.total, psutil.swap_memory().used


def directory_bytes(path):
    total = 0
    for directory, _, names in os.walk(path):
        for name in names:
            try:
                info = os.lstat(os.path.join(directory, name))
            except OSError:
                continue
            total += info.st_size
    return total


class Watchdog:
    def __init__(self, broker, limits=Limits(), *, tree=tree_usage, host=host_state, size=directory_bytes,
                 kill=None, clock=time.monotonic, resource_trace=False):
        self.broker, self.limits = broker, limits
        self.tree, self.host, self.size, self.clock = tree, host, size, clock
        self.kill = kill or (lambda pid: os.kill(pid, signal.SIGKILL))
        self.lock = threading.Lock()
        self.sessions = {}            # agent -> (root pid, workdir)
        self.warned = set()
        self.swap = []                # (time, swap used)
        self.healthy_since = None
        self.last_workdir_check = float("-inf")
        self.paused_at = None
        self.aborted = None
        self.unmeasured_before = set(UNMEASURED)   # left by an earlier trial in this process
        self.unmeasured_logged = False
        self.stop = threading.Event()
        self.thread = None
        self.trace = None
        if resource_trace:
            from orchestrator.resource_trace import ResourceTrace
            self.trace = ResourceTrace(broker.directory, limits)

    def register(self, agent, pid, workdir):
        with self.lock:
            self.sessions[agent] = (pid, Path(workdir))

    def unregister(self, agent):
        with self.lock:
            self.sessions.pop(agent, None)

    def __enter__(self):
        if self.trace is not None:
            self.trace.start()
        self.thread = threading.Thread(target=self._loop, name="qr-watchdog", daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        if self.thread is not None:
            self.thread.join()
        self.broker.paused = None
        if self.trace is not None:
            self.trace.close()

    def _loop(self):
        while not self.stop.wait(self.limits.interval):
            try:
                self.tick()
            except Exception as exc:   # the guard must never take a trial down
                if self.trace is not None:
                    self.trace.errors["watchdog"] += 1
                self.broker.log("watchdog_error", error=str(exc)[:300])

    def _hit(self, kind, **fields):
        self.broker.log("guard_hit", kind=kind, **fields)

    def tick(self):
        limits, now = self.limits, self.clock()
        with self.lock:
            sessions = dict(self.sessions)
        usage = {}
        for agent, (pid, _) in sessions.items():
            total, descendants = self.tree(pid)
            usage[agent] = (total, descendants)
            if total > limits.agent_hard and descendants:
                used, victim = max(descendants)
                self._kill(victim)
                self._hit("agent_memory_kill", agent=agent, pid=victim, process_bytes=used, tree_bytes=total,
                          limit=limits.agent_hard)
            elif total > limits.agent_soft and agent not in self.warned:
                self.warned.add(agent)
                self._hit("agent_memory_soft", agent=agent, tree_bytes=total, limit=limits.agent_soft)
        unmeasured = UNMEASURED - self.unmeasured_before
        if unmeasured and not self.unmeasured_logged:
            self.unmeasured_logged = True
            self._hit("memory_unmeasured", pids=sorted(unmeasured)[:5], metric=MEMORY_METRIC)
        available, swap = self.host()
        self.swap = [(t, s) for t, s in self.swap if now - t <= limits.swap_window] + [(now, swap)]
        growth = swap - min(s for _, s in self.swap)
        if available < limits.kill_below:
            candidates = [(used, pid, agent) for agent, (_, items) in usage.items() for used, pid in items]
            if candidates:
                used, victim, agent = max(candidates)
                self._kill(victim)
                self._hit("host_memory_kill", agent=agent, pid=victim, process_bytes=used, available=available)
        reason = None
        if available < limits.pause_below:
            reason = f"host memory low: {available:.0%} available"
        elif growth > limits.swap_growth:
            reason = f"swap grew {growth / GIB:.1f} GiB in {limits.swap_window:.0f} s"
        if reason:
            self.healthy_since = None
            if self.broker.paused is None:
                self.broker.paused = reason
                self.paused_at = now
                self.broker.log("host_pause", reason=reason, available=available, swap_bytes=swap)
            elif self.aborted is None and now - self.paused_at > limits.max_pause:
                self.aborted = f"scoring paused {now - self.paused_at:.0f} s for host memory ({reason})"
                self.broker.log("host_pause_abort", reason=self.aborted)
        elif self.broker.paused is not None:
            if available >= limits.resume_above:
                self.healthy_since = self.healthy_since if self.healthy_since is not None else now
                if now - self.healthy_since >= limits.resume_after:
                    self.broker.log("host_resume", paused_for=self.broker.paused, available=available,
                                    pause_seconds=now - self.paused_at)
                    self.broker.paused = None
                    self.healthy_since = None
                    self.paused_at = None
            else:
                self.healthy_since = None
        if now - self.last_workdir_check >= limits.workdir_interval:
            self.last_workdir_check = now
            for agent, (_, workdir) in sessions.items():
                self._check_workdir(agent, workdir)
        if self.trace is not None:
            self.trace.sample(self.broker, usage, available, swap, growth)

    def _check_workdir(self, agent, workdir):
        limits = self.limits
        size = self.size(workdir)
        blocked = self.broker.blocked_agents
        if size > limits.workdir_hard:
            if agent not in blocked:
                self._hit("workdir_hard", agent=agent, bytes=size, limit=limits.workdir_hard)
            blocked[agent] = (f"your working directory holds {size / GIB:.1f} GiB, above the "
                              f"{limits.workdir_hard / GIB:.0f} GiB limit. Delete large intermediate files "
                              "(arrays, panels, pickles) and retry")
        else:
            blocked.pop(agent, None)
            if size > limits.workdir_warn and ("workdir", agent) not in self.warned:
                self.warned.add(("workdir", agent))
                self._hit("workdir_warn", agent=agent, bytes=size, limit=limits.workdir_warn)

    def _kill(self, pid):
        try:
            self.kill(pid)
        except (ProcessLookupError, PermissionError):
            pass

    def wait_until_resumed(self, agent):
        """Block a session launch while scoring is paused for host memory; give up with HostPressure
        when the pause has lasted longer than `max_pause`."""
        logged = False
        while self.broker.paused and not self.stop.is_set():
            if self.aborted:
                raise HostPressure(f"{agent} ({HOST_PRESSURE}): {self.aborted}")
            if not logged:
                self.broker.log("launch_held", agent=agent, reason=self.broker.paused)
                logged = True
            time.sleep(min(5, self.limits.interval))
        if self.aborted:
            raise HostPressure(f"{agent} ({HOST_PRESSURE}): {self.aborted}")
