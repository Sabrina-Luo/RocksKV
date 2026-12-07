"""Real Native CPU behavior; no DaseR implementation or model test double."""
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from revkv.native.access_aware_rebase import Source
from revkv.native.errors import NativeConflict
from revkv.native.maintenance_controller import RevisionController, integer_period
from revkv.native.metric_maintenance import adaptive_decision
from revkv.native.policy_config import MetricConfig, PolicyConfigError, load_calibration_profile
from revkv.native.service import NativeRevKVService
from revkv.product.http import create_app

ROOT = Path(__file__).resolve().parents[1]
PATCH = '02bea95f98b172c610c5cb68d19ec73e4033b0a6094c2614a0ca0e623f3e6287'


@pytest.fixture
def service(tmp_path):
    with NativeRevKVService.open(tmp_path / 'native.db',
            library_path=os.environ['REVKV_NATIVE_LIBRARY'], expected_patch_sha256=PATCH) as instance:
        yield instance


def test_private_dependency_and_runtime_profile_are_absent():
    assert importlib.util.find_spec('daser') is None
    assert not (ROOT / 'vendor').exists()
    assert not (ROOT / 'native/daser').exists()
    with pytest.raises(PolicyConfigError, match='cannot read policy/profile'):
        load_calibration_profile()


def test_native_http_writes_remain_real_and_inference_fails_without_dependency(service):
    with TestClient(create_app(service=service), base_url='http://127.0.0.1', raise_server_exceptions=False) as client:
        health = client.get('/api/v1/health').json()['result']
        assert health['storage'] == 'MODIFIED_ROCKSDB_NATIVE'
        assert health['capabilities']['analyze'] is False
        key = dict(tenant_id='cpu', doc_id='review-document')
        created = client.post('/api/v1/create', json=dict(key, text='Window: 10 hours.\n', request_id='create'))
        assert created.status_code == 201
        head = created.json()['result']
        patch = dict(key, expected_revision=head['revision'], expected_epoch=head['document_epoch'],
                     expected_generation=head['generation'], start_byte=8, end_byte=10,
                     replacement_text='12', request_id='update')
        assert client.post('/api/v1/patch', json=patch).status_code == 200
        current = client.post('/api/v1/get', json=key).json()['result']
        assert current['content_utf8'] == 'Window: 12 hours.\n'
        patch['request_id'] = 'stale-write'
        assert client.post('/api/v1/patch', json=patch).status_code == 409
        inference = client.post('/api/v1/analyze', json=dict(key, question='Current window?', mode='full'))
        assert inference.status_code == 503
        assert inference.json()['ok'] is False


def test_metric_reads_native_geometry_and_controller_commits_only_successful_updates(service):
    service.create('cpu', 'policy-document', 'Window: 10 hours.\n', 'create')
    initial = Source.read(service.store.get_policy_metadata('cpu', 'policy-document'))
    parameters = json.loads((ROOT / 'configs/maintenance.json').read_text())
    config = dict(schema='rockskv.v464.revision-economic.v1', context_signature='CPU_TEST_INPUT',
                  completed_intervals=4, queries_per_completed_interval=2,
                  proxy=parameters['proxy'], domain=parameters['domain'])
    controller = RevisionController(config, 'CPU_TEST_INPUT')
    key = ('cpu', 'policy-document')
    controller.commit(key, initial)
    service.patch(*key, initial.revision, 'update', '12', start_byte=8, end_byte=10,
                  expected_epoch=initial.epoch, expected_generation=initial.generation)
    source = Source.read(service.store.get_policy_metadata(*key))
    controller.commit(key, source, hunks=1)
    with pytest.raises(NativeConflict):
        service.patch(*key, initial.revision, 'stale', '99', start_byte=8, end_byte=10,
                      expected_epoch=initial.epoch, expected_generation=initial.generation)
    assert controller.states[key].age == 1
    result = adaptive_decision(service, *key, source, None, None, [], 32784,
                               capture_geometry=True,
                               config=MetricConfig(min_generation_updates=1, min_effective_edit_ratio=0))
    assert result['folded_verified'] and result['action']
    assert result['actual_kv_residency'] == 'UNKNOWN'
    qualified, reasons, history = controller.interval_qualification(controller.states[key], source)
    assert not qualified and 'FOUR_COMPLETED_BUSINESS_INTERVALS_REQUIRED' in reasons
    service.compact(*key, 'rebase', expected_revision=source.revision,
                    expected_epoch=source.epoch, expected_generation=source.generation)
    published = Source.read(service.store.get_policy_metadata(*key))
    assert controller.published(key, source, published, succeeded=True)
    assert controller.states[key].age == 0


def test_conditional_integer_period_from_recorded_numeric_costs():
    parameters = json.loads((ROOT / 'configs/maintenance.json').read_text())['proxy']
    assert integer_period(0, parameters['b_point'], parameters['c_proxy_point']) == 27
    assert integer_period(0, parameters['b_low'], parameters['c_proxy_high']) == 38
    assert integer_period(0, 0, 100) is None
    with pytest.raises(ValueError):
        integer_period(0, -1, 100)
