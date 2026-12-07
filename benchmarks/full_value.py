"""Ordinary RocksDB baseline: one complete current value per document."""

from __future__ import annotations

import ctypes as c
import hashlib
from pathlib import Path
import struct


class FullValueDB:
    """Same built RocksDB core, normal Put/Get, sync WAL, serialized writer.

    This benchmark abstraction has no Merge, Owner, Rebase or outbox. The
    sole writer checks the committed revision and hash before each sync Put.
    """

    def __init__(self, library: Path, path: Path, *, create: bool,
                 write_buffer_size: int | None = None):
        self.lib = c.CDLL(str(library.resolve(strict=True)))
        ptr, num, flag, text = c.c_void_p, c.c_size_t, c.c_ubyte, c.c_char_p
        error = c.POINTER(ptr)
        for name, result, args in (
            ("options_create", ptr, ()),
            ("options_destroy", None, (ptr,)),
            ("options_set_create_if_missing", None, (ptr, flag)),
            ("options_set_compression", None, (ptr, c.c_int)),
            ("open", ptr, (ptr, text, error)),
            ("close", None, (ptr,)),
            ("writeoptions_create", ptr, ()),
            ("writeoptions_set_sync", None, (ptr, flag)),
            ("writeoptions_destroy", None, (ptr,)),
            ("readoptions_create", ptr, ()),
            ("readoptions_destroy", None, (ptr,)),
            ("put", None, (ptr, ptr, text, num, text, num, error)),
            ("get", ptr, (ptr, ptr, text, num, c.POINTER(num), error)),
            ("free", None, (ptr,)),
        ):
            fn = getattr(self.lib, f"rocksdb_{name}")
            fn.restype, fn.argtypes = result, list(args)
            setattr(self, f"_{name}", fn)
        opts = self._options_create()
        err = ptr()
        try:
            self._options_set_create_if_missing(opts, create)
            self._options_set_compression(opts, 0)  # no compression
            if write_buffer_size is not None:
                if type(write_buffer_size) is not int or write_buffer_size<=0:
                    raise ValueError('write_buffer_size must be positive')
                fn=self.lib.rocksdb_options_set_write_buffer_size
                fn.restype,fn.argtypes=None,[ptr,num];fn(opts,write_buffer_size)
                fn=self.lib.rocksdb_options_set_level0_file_num_compaction_trigger
                fn.restype,fn.argtypes=None,[ptr,c.c_int];fn(opts,2)
            self.handle = self._open(opts, str(path).encode(), c.byref(err))
            self._check(err)
            if not self.handle:
                raise RuntimeError("ordinary RocksDB open returned a null handle")
        finally:
            self._options_destroy(opts)
        self.rd = self._readoptions_create()
        self.wr = self._writeoptions_create()
        self._writeoptions_set_sync(self.wr, 1)

    def _check(self, err):
        if err:
            try:
                raise RuntimeError(c.string_at(err).decode(errors="replace"))
            finally:
                self._free(err)

    def get(self, key: str) -> tuple[int, bytes]:
        encoded = key.encode()
        length, err = c.c_size_t(), c.c_void_p()
        data = self._get(self.handle, self.rd, encoded, len(encoded),
                         c.byref(length), c.byref(err))
        self._check(err)
        if not data:
            raise KeyError(key)
        try:
            val = c.string_at(data, length.value)
        finally:
            self._free(data)
        if len(val) <= 8:
            raise ValueError("invalid full-value record")
        return struct.unpack_from(">Q", val)[0], val[8:]

    def put(self, key: str, revision: int, value: bytes) -> None:
        encoded = key.encode()
        data = struct.pack(">Q", revision) + value
        err = c.c_void_p()
        self._put(self.handle, self.wr, encoded, len(encoded), data, len(data), c.byref(err))
        self._check(err)

    def apply(self, key: str, revision: int, transition: dict) -> str:
        existing, old = self.get(key)
        if existing != revision or hashlib.sha256(old).hexdigest() != transition["old_sha256"]:
            raise ValueError("ordinary RocksDB source CAS failed")
        parts, cursor = [], 0
        for edit in transition["edits"]:
            start, end = edit["start_byte"], edit["end_byte"]
            if (not cursor <= start <= end <= len(old)
                    or hashlib.sha256(old[start:end]).hexdigest() != edit["old_sha256"]):
                raise ValueError("ordinary RocksDB compound preimage failed")
            parts.extend((old[cursor:start], bytes.fromhex(edit["replacement_hex"])))
            cursor = end
        after = b"".join([*parts, old[cursor:]])
        after.decode("utf-8", errors="strict")
        digest = hashlib.sha256(after).hexdigest()
        if digest != transition["new_sha256"]:
            raise ValueError("ordinary RocksDB result CAS failed")
        self.put(key, revision + 1, after)
        return digest

    def close(self) -> None:
        if self.handle:
            self._close(self.handle)
            self._writeoptions_destroy(self.wr)
            self._readoptions_destroy(self.rd)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
