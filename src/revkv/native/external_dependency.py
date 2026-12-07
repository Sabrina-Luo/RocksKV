"""Explicit unavailable boundary for the non-distributed external dependency.

This module is not a transport, cache engine, protocol implementation or test
substitute. It supplies RocksKV errors and rejects operations requiring the
withheld dependency before any network access or Native mutation.
"""
from .errors import NativeEngineError

class DaseRError(NativeEngineError):
    """DaseR control/data plane rejected or could not serve a request."""

    code = "DASER_ERROR"


class DaseRUnavailable(DaseRError):
    code = "DASER_UNAVAILABLE"


class DaseRConflict(DaseRError):
    code = "DASER_CONFLICT"



def require_external_dependency(*args, **kwargs):
    raise DaseRUnavailable(
        "The external dependency and its transport are not distributed in this snapshot"
    )
