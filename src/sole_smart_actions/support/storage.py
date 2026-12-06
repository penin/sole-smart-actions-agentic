"""Safe local persistence: atomic JSON writes, an inter-process lock file and append-only JSONL logs.

* Atomic write: write a temporary file in the same folder, flush + fsync, then ``os.replace`` (atomic on Windows and
  POSIX). Readers never see a half-written file. OneDrive (or an antivirus) can hold a file open for a moment, so the
  replace is retried briefly instead of failing at once.
* Lock: ``<file>.lock`` created with O_CREAT | O_EXCL (works across processes, no dependency). A lock older than
  ``stale_seconds`` (crashed writer) is broken. A threading lock serialises writers inside one process.
"""

from __future__ import annotations

import json
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path

_thread_locks: dict[str, threading.RLock] = {}
_guard = threading.Lock()


class LockTimeout(RuntimeError):
    pass


def _thread_lock(path: Path) -> threading.RLock:
    with _guard:
        return _thread_locks.setdefault(str(path.resolve()), threading.RLock())


@contextmanager
def file_lock(path: str | Path, timeout: float = 10.0, stale_seconds: float = 120.0):
    path = Path(path)
    lock_path = path.with_name(path.name + ".lock")
    tl = _thread_lock(path)
    if not tl.acquire(timeout=timeout):
        raise LockTimeout(f"timed out waiting for {path.name}")
    fd = None
    try:
        deadline = time.monotonic() + timeout
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        while True:
            try:
                fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f"{os.getpid()} {time.time():.0f}".encode())
                break
            except FileExistsError:
                try:
                    if time.time() - lock_path.stat().st_mtime > stale_seconds:
                        lock_path.unlink(missing_ok=True)       # a crashed writer left it behind
                        continue
                except FileNotFoundError:
                    continue
                if time.monotonic() > deadline:
                    raise LockTimeout(f"{path.name} is locked by another process") from None
                time.sleep(0.05)
        yield
    finally:
        if fd is not None:
            os.close(fd)
            try:
                lock_path.unlink(missing_ok=True)
            except OSError:
                pass
        tl.release()


def atomic_write_text(path: str | Path, text: str, retries: int = 20) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    for attempt in range(retries):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:                     # file briefly held by OneDrive / antivirus / a reader
            if attempt == retries - 1:
                tmp.unlink(missing_ok=True)
                raise
            time.sleep(0.1 * (attempt + 1))


def atomic_write_json(path: str | Path, data) -> None:
    atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def read_json(path: str | Path, default=None, retries: int = 5):
    path = Path(path)
    for attempt in range(retries):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return default
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(0.1 * (attempt + 1))


def append_jsonl(path: str | Path, item: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(path):
        with open(path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())


def read_jsonl(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue                           # a torn last line never breaks the reader
    return out
