"""Process-level ownership for the single E1 RocksDB primary writer."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any

from revkv.r1_campaign import current_process_identity, utc_now


class PrimaryWriterError(RuntimeError):
    code = "PRIMARY_WRITER_ACTIVE"

    def __init__(self, message: str, *, lock_path: str) -> None:
        super().__init__(message)
        self.lock_path = lock_path


def primary_lock_path(database_path: str | Path) -> Path:
    path = Path(database_path).expanduser().absolute().resolve(strict=False)
    digest = hashlib.sha256(os.fsencode(path)).hexdigest()[:16]
    return path.parent / f".{path.name}.revkv-e1-primary-{digest}.lock"


class PrimaryWriterLock:
    """A nonblocking sidecar lock acquired before RocksDB is opened.

    RocksDB's own LOCK remains the second line of defence.  This sidecar gives
    online/offline CLI callers a stable, typed conflict before they construct a
    second store instance.
    """

    def __init__(self, database_path: str | Path) -> None:
        self.database_path = str(
            Path(database_path).expanduser().absolute().resolve(strict=False)
        )
        self.path = primary_lock_path(self.database_path)
        self._stream = None
        if self.path.exists() and self.path.is_symlink():
            raise PrimaryWriterError(
                "primary writer lock cannot be a symlink",
                lock_path=str(self.path),
            )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_RDWR | os.O_CREAT | os.O_CLOEXEC
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        descriptor = -1
        stream = None
        try:
            descriptor = os.open(self.path, flags, 0o600)
            if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                raise PrimaryWriterError(
                    "primary writer lock must be a regular file",
                    lock_path=str(self.path),
                )
            stream = os.fdopen(descriptor, "r+", encoding="utf-8")
            descriptor = -1
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                stream.close()
                raise PrimaryWriterError(
                    "another RevKV service or offline writer owns this database",
                    lock_path=str(self.path),
                ) from exc
            self._stream = stream
            identity = current_process_identity()
            self._evidence = {
                "schema": "revkv.e1.primary-writer.v1",
                "scope": "SINGLE_ROCKSDB_PRIMARY_WRITER",
                "database_path": self.database_path,
                "lock_path": str(self.path),
                "pid": identity.pid,
                "start_ticks": identity.start_ticks,
                "uid": identity.uid,
                "acquired_at": utc_now(),
            }
            stream.seek(0)
            stream.truncate()
            json.dump(self._evidence, stream, sort_keys=True, separators=(",", ":"))
            stream.flush()
            os.fsync(stream.fileno())
        except (OSError, PrimaryWriterError) as exc:
            if stream is not None and not stream.closed:
                stream.close()
            if descriptor >= 0:
                os.close(descriptor)
            if isinstance(exc, PrimaryWriterError):
                raise
            raise PrimaryWriterError(
                "cannot acquire the primary writer sidecar lock",
                lock_path=str(self.path),
            ) from exc

    def evidence(self) -> dict[str, Any]:
        if self._stream is None:
            raise PrimaryWriterError(
                "primary writer lock is not held", lock_path=str(self.path)
            )
        return dict(self._evidence)

    def close(self) -> dict[str, Any]:
        if self._stream is None:
            return {
                **self._evidence,
                "release_verified": True,
                "already_released": True,
            }
        fcntl.flock(self._stream.fileno(), fcntl.LOCK_UN)
        self._stream.close()
        self._stream = None
        return {
            **self._evidence,
            "released_at": utc_now(),
            "release_verified": True,
        }

    def __enter__(self) -> "PrimaryWriterLock":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


__all__ = ["PrimaryWriterError", "PrimaryWriterLock", "primary_lock_path"]
