"""RocksKV compatibility descriptor only; no private runtime observer is included.

This module does not create current-runtime proofs or launch an inference stack.
The original private-bound live observation/bootstrap path is withheld.
"""
from dataclasses import dataclass

_SEAL=object()

@dataclass(frozen=True)
class CalibrationCompatibility:
    actual_signature: str
    reference_profile_sha256: str
    binding_sha256: str
    incarnation: tuple
    _seal: object

    def matches(self,profile,signature):
        return self._seal is _SEAL and self.actual_signature==signature and self.reference_profile_sha256==profile.sha256

