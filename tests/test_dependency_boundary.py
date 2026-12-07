"""The excluded dependency cannot silently enable a partial GPU runtime."""
from pathlib import Path
import pytest
from revkv.native.external_dependency import DaseRUnavailable, require_external_dependency
from revkv.native.service import NativeRevKVService
from revkv.product.request_metrics import snapshot


def test_missing_transport_is_explicit():
    assert not (Path(__file__).resolve().parents[1] / 'src/revkv/native/daser.py').exists()
    with pytest.raises(DaseRUnavailable, match='not distributed'):
        require_external_dependency()


def test_configuring_an_endpoint_does_not_open_native_storage(tmp_path):
    db = tmp_path / 'must-not-open.db'
    with pytest.raises(DaseRUnavailable, match='not distributed'):
        NativeRevKVService.open(db, library_path=tmp_path / 'absent.so',
            expected_patch_sha256='0'*64, daser_url='http://127.0.0.1:1')
    assert not db.exists()


def test_private_telemetry_fails_before_network_access():
    with pytest.raises(DaseRUnavailable, match='not distributed'):
        snapshot('http://127.0.0.1:1', 'http://127.0.0.1:2')
