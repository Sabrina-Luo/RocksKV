"""Release workload integrity and offline scoring; no model execution."""
from copy import deepcopy
import pytest
from benchmarks.workload import apply, load, materialize, validate
from benchmarks.scoring import score_system


def test_original_system_workload_and_evidence():
    workload = load('system')
    versions = materialize(workload)
    assert sum(map(len, versions.values())) == 203
    assert validate(workload, versions) == dict(UPDATE=203, QUERY=213, MAINTENANCE_CANDIDATE=2)
    event = next(e for e in workload['events'] if e['kind']=='QUERY')
    doc = workload['documents'][event['document']]
    q = next(q for q in doc['questions'] if q['question_id']==event['question_id'])
    answer = q['versions'][str(event['depth'])]['canonical_answer']
    assert score_system(answer,doc,q,event['depth'])['fact_exact_pass']
    assert not score_system(answer+' with extra content',doc,q,event['depth'])['fact_exact_pass']


def test_corrupt_patch_preimage_is_rejected():
    workload = load('system')
    versions = materialize(workload)
    t = deepcopy(workload['documents']['P']['transitions'][0])
    t['edits'][0]['old_sha256'] = '0'*64
    with pytest.raises(ValueError, match='source-snapshot'):
        apply(versions['P'][0],t)


def test_future_revision_query_is_rejected():
    workload = load('system')
    versions = materialize(workload)
    event = next(e for e in workload['events'] if e['kind']=='QUERY')
    event['depth'] += 1
    with pytest.raises(ValueError, match='committed version'):
        validate(workload, versions)
