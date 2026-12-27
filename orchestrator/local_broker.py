"""Per-session broker transport for seats with no network. Only the launcher calls the broker."""
from contextlib import contextmanager, ExitStack
import fcntl
import json
import os
from pathlib import Path
import secrets
import select
import stat
from tempfile import TemporaryDirectory
from threading import Event, Thread
import time


MAX_REQUEST = 256 * 1024
TIMEOUT = 20


def _open(stack, path, flags, directory=None):
    fd = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    stack.callback(os.close, fd)
    if directory is not None and not stat.S_ISFIFO(os.fstat(fd).st_mode):
        raise ValueError("Invalid broker FIFO")
    return fd


def _wait(fd, write, deadline, stop):
    while not stop.is_set():
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("Local broker timed out")
        r, w, _ = select.select([] if write else [fd], [fd] if write else [], [], min(left, 0.2))
        if r or w:
            return
    raise InterruptedError("Local broker stopped")


def _send(fd, payload, deadline, stop):
    remaining = memoryview(payload + b"\n")
    while remaining:
        _wait(fd, True, deadline, stop)
        try:
            remaining = remaining[os.write(fd, remaining):]
        except BlockingIOError:
            continue


def _receive(fd, deadline, stop, limit=None):
    # One outstanding request per channel. Drain oversized frames without keeping them in memory.
    data = bytearray()
    oversized = False
    while True:
        _wait(fd, False, deadline, stop)
        try:
            chunk = os.read(fd, 65536)
        except BlockingIOError:
            continue
        if not chunk:
            raise BrokenPipeError("Local broker closed")
        if limit is not None and len(data) + len(chunk.rstrip(b"\n")) > limit:
            oversized = True
        if not oversized:
            data.extend(chunk)
        if b"\n" in chunk:
            if oversized:
                raise ValueError("Invalid request size")
            return json.loads(data)


def _serve(incoming, outgoing, request, token, stop):
    while not stop.is_set():
        try:
            # Start the frame timeout on arrival, not at the end of the previous request.
            _wait(incoming, False, time.monotonic() + TIMEOUT, stop)
            call_id = None
            try:
                message = _receive(incoming, time.monotonic() + TIMEOUT, stop, MAX_REQUEST)
                if isinstance(message, dict):
                    call_id = message.get("id")
                if not isinstance(message, dict) or not secrets.compare_digest(message.get("token", ""), token):
                    raise ValueError("Invalid session token")
                action, data = message.get("action"), message.get("data")
                if not isinstance(action, str) or not action.isidentifier() or not isinstance(data, dict):
                    raise ValueError("Invalid broker request")
                reply = json.dumps({"id": call_id, "result": request(action, data)}).encode()
            except (ValueError, TypeError, OSError, RecursionError) as exc:
                reply = json.dumps({"id": call_id, "error": str(exc)}).encode()
            _send(outgoing, reply, time.monotonic() + TIMEOUT, stop)
        except TimeoutError:
            continue
        except InterruptedError:
            return


@contextmanager
def channel(workdir, request, token):
    """Pin both pipe descriptors before starting the seat. Never reopen paths under its control."""
    with TemporaryDirectory(dir=workdir, prefix=".qr-") as folder, ExitStack() as stack:
        directory = _open(stack, folder, os.O_RDONLY | os.O_DIRECTORY)
        for name in ("request", "response"):
            os.mkfifo(name, 0o600, dir_fd=directory)
        # Keep both ends open across qr-* invocations, including when there is no client.
        incoming = _open(stack, "request", os.O_RDWR, directory)
        outgoing = _open(stack, "response", os.O_RDWR, directory)
        stop = Event()
        thread = Thread(target=_serve, args=(incoming, outgoing, request, token, stop), daemon=True)
        thread.start()
        try:
            yield f"fifo://{Path(folder).absolute()}"
        finally:
            stop.set()
            thread.join()


def post(endpoint, token, action, data):
    call_id = secrets.token_hex(12)
    payload = json.dumps({"id": call_id, "token": token, "action": action, "data": data}).encode()
    if len(payload) > MAX_REQUEST:
        raise ValueError("Invalid request size")
    folder = Path(endpoint.removeprefix("fifo://"))
    if not folder.is_absolute():
        raise ValueError("Broker directory must be absolute")
    deadline, stop = time.monotonic() + TIMEOUT, Event()
    with ExitStack() as stack:
        directory = _open(stack, folder, os.O_RDONLY | os.O_DIRECTORY)
        # macOS supports flock on the directory but not the FIFO. Hold it through the reply.
        while True:
            try:
                fcntl.flock(directory, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Local broker busy")
                time.sleep(0.01)
        outgoing = _open(stack, "request", os.O_WRONLY, directory)
        incoming = _open(stack, "response", os.O_RDONLY, directory)
        _send(outgoing, payload, deadline, stop)
        reply = _receive(incoming, deadline, stop)
        if reply.get("id") != call_id:
            raise ValueError("Local broker response does not match request")
        if "error" in reply:
            raise ValueError(reply["error"])
        return reply["result"]
