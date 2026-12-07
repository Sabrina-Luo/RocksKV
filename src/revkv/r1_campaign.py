"""Process-identity helpers retained for the Native single-writer lock."""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timezone
import os
from pathlib import Path


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass(frozen=True)
class ProcessIdentity:
    pid: int
    ppid: int
    process_group_id: int
    session_id: int
    start_ticks: int
    uid: int
    command: list[str]

    def key(self) -> tuple[int, int]:
        return (self.pid, self.start_ticks)


def _read_uid(pid: int) -> int:
    for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines():
        if line.startswith("Uid:"):
            return int(line.split()[1])
    raise ProcessLookupError(f"Uid is absent for PID {pid}")


def read_process_identity(pid: int) -> ProcessIdentity:
    """Read the fields that make a Linux PID resistant to PID-reuse confusion."""

    stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    right_parenthesis = stat.rfind(")")
    if right_parenthesis < 0:
        raise ProcessLookupError(f"malformed /proc stat for PID {pid}")
    # Values after the command begin at proc(5) field 3 (state).  Therefore
    # ppid/pgrp/session/starttime are indices 1/2/3/19 in this suffix.
    fields = stat[right_parenthesis + 2 :].split()
    command_bytes = Path(f"/proc/{pid}/cmdline").read_bytes()
    command = [
        item.decode("utf-8", errors="backslashreplace")
        for item in command_bytes.split(b"\0") if item
    ]
    return ProcessIdentity(
        pid=pid,
        ppid=int(fields[1]),
        process_group_id=int(fields[2]),
        session_id=int(fields[3]),
        start_ticks=int(fields[19]),
        uid=_read_uid(pid),
        command=command,
    )


def current_process_identity() -> ProcessIdentity:
    return read_process_identity(os.getpid())

