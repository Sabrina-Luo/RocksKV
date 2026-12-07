"""Standalone HTTP API regression tests with the real Native database."""
import hashlib
import os
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from revkv.native.service import NativeRevKVService
from revkv.product.http import create_app

ROOT = Path(__file__).resolve().parents[1]
PATCH = '02bea95f98b172c610c5cb68d19ec73e4033b0a6094c2614a0ca0e623f3e6287'
KEY = dict(tenant_id='core-api', doc_id='document')


@pytest.fixture
def client(tmp_path):
    with NativeRevKVService.open(tmp_path/'native.db', library_path=os.environ['REVKV_NATIVE_LIBRARY'],
                                expected_patch_sha256=PATCH) as service:
        with TestClient(create_app(service=service),base_url='http://127.0.0.1',
                        raise_server_exceptions=False) as api:
            yield api


def create(client, text='Window: 10 hours.\nRetries: 3.\n'):
    result=client.post('/api/v1/create',json=dict(KEY,text=text,request_id='create'))
    assert result.status_code==201
    return result.json()['result']


def fence(head):
    return dict(expected_epoch=head['document_epoch'],expected_generation=head['generation'],
                expected_revision=head['revision'],expected_content_sha256=head['sha256'])


def test_standalone_api_has_no_display_assets_or_routes(client,tmp_path):
    assert not (ROOT/'frontend').exists()
    assert not (ROOT/'src/revkv/product/static').exists()
    assert not list(ROOT.rglob('node_modules'))
    assert client.get('/api/v1/health').json()['result']['storage']=='MODIFIED_ROCKSDB_NATIVE'
    for route in ['/','/demo/','/static/app.js','/api/v1/demo/overview']:
        response=client.get(route)
        assert response.status_code==404
        assert response.json()['error']['code']=='HTTP_NOT_FOUND'
    assert not list(tmp_path.rglob('*.sqlite'))


def test_compound_preview_save_rebase_and_history_remain_native(client):
    original='Window: 10 hours.\nRetries: 3.\n'
    head=create(client,original)
    changed=original.replace('10','12').replace('3.','4.')
    second=original.index('3.')
    body=dict(KEY,**fence(head),request_id='compound',result_content_sha256=hashlib.sha256(changed.encode()).hexdigest(),
              hunks=[dict(start_byte=8,end_byte=10,expected_old='10',replacement='12'),
                     dict(start_byte=second,end_byte=second+1,expected_old='3',replacement='4')])
    response=client.post('/api/v1/patch-multi',json=body)
    assert response.status_code==200,response.text
    current=client.post('/api/v1/get',json=KEY).json()['result']
    assert current['content_utf8']==changed and current['revision']==head['revision']+1
    proposal=changed.replace('4.','5.')
    edit=dict(KEY,**fence(current),proposed_text=proposal)
    assert client.post('/api/v1/edit-preview',json=edit).status_code==200
    assert client.post('/api/v1/get',json=KEY).json()['result']['sha256']==current['sha256']
    saved=client.post('/api/v1/save-document',json=dict(edit,request_id='save'))
    assert saved.status_code==201,saved.text
    assert client.post('/api/v1/save-document',json=dict(edit,request_id='stale-save')).status_code==409
    current=client.post('/api/v1/get',json=KEY).json()['result']
    assert current['content_utf8']==proposal and current['revision']==head['revision']+2
    assert client.post('/api/v1/history',json=KEY).status_code==200
    unavailable=client.post('/api/v1/cache-status',json=KEY)
    assert unavailable.status_code==503
    assert unavailable.json()['error']['code']=='DASER_NOT_CONFIGURED'
    assert client.post('/api/v1/maintenance-decision',json=KEY).status_code==200
    compact=dict(KEY,**{k:v for k,v in fence(current).items() if k!='expected_content_sha256'},request_id='rebase')
    response=client.post('/api/v1/compact',json=compact)
    assert response.status_code==200,response.text
    rebased=client.post('/api/v1/get',json=KEY).json()['result']
    assert rebased['generation']==current['generation']+1
    assert rebased['revision']==current['revision'] and rebased['sha256']==current['sha256']


def test_selector_preview_keeps_question_contract_and_native_fences(client):
    head=create(client)
    business='What is the current window?'
    body=dict(KEY,**fence(head),business_question=business,answer_protocol='Answer briefly.\n',
              question='Answer briefly.\n'+business)
    response=client.post('/api/v1/selector-preview',json=body)
    assert response.status_code==200,response.text
    result=response.json()['result']
    assert result['document']['sha256']==head['sha256']
    assert result['execution']['model_called'] is False
    assert result['execution']['owner_mutated'] is False
    assert client.post('/api/v1/selector-preview',json=dict(body,question=business)).status_code==422
    assert client.post('/api/v1/selector-preview',json=dict(body,expected_content_sha256='0'*64)).status_code==409
    missing=client.post('/api/v1/analyze',json=dict(KEY,question=business,mode='full'))
    assert missing.status_code==503 and missing.json()['ok'] is False


def test_confirmed_delete_retains_native_cas_and_http_security(client):
    head=create(client)
    body=dict(KEY,expected_epoch=head['document_epoch'],expected_revision=head['revision'],
              expected_content_sha256=head['sha256'],request_id='delete',confirm_doc_id=KEY['doc_id'])
    assert client.post('/api/v1/delete',json=dict(body,confirm_doc_id='different')).status_code==422
    assert client.post('/api/v1/delete',json=dict(body,expected_content_sha256='0'*64)).status_code==409
    assert client.post('/api/v1/delete',json=body).status_code==200
    assert client.post('/api/v1/get',json=KEY).status_code==404
    assert client.get('/api/v1/health',headers={'host':'untrusted.example'}).status_code==400
    assert client.get('/api/v1/health').headers['x-content-type-options']=='nosniff'
