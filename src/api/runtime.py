"""Single-owner API runtime coordination, not a distributed state store.

A lifetime OS file lease rejects a second API process using the same registry.
Within that owner, routes use a bounded-wait reentrant lock. In-memory snapshots
can be rolled back; already durable registry/journal/artifact writes cannot.
"""

import os
from pathlib import Path
import threading

from filelock import FileLock, Timeout


class RuntimeBusyError(RuntimeError):
    pass


class RuntimeCoordinator:
    def __init__(self):
        self.lock = threading.RLock()
        self._leases = {}

    def ensure_owner(self, registry_path):
        key = str(Path(registry_path).resolve())
        lease = self._leases.get(key)
        if lease is not None and lease[0] == os.getpid():
            return
        # Do not reuse inherited ownership after fork.
        if lease is not None:
            self._leases.pop(key)
        path = Path(key + ".runtime.lock")
        path.parent.mkdir(parents=True, exist_ok=True)
        lock = FileLock(path, timeout=0, thread_local=False)
        try:
            lock.acquire()
        except Timeout as exc:
            raise RuntimeBusyError(
                "Another API process owns this registry's in-memory runtime. Run one worker per registry."
            ) from exc
        self._leases[key] = (os.getpid(), lock)

    def close(self):
        with self.lock:
            for pid, lease in self._leases.values():
                if pid == os.getpid():
                    lease.release(force=True)
            self._leases.clear()
