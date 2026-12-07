"""CPU replay of frozen document events; NOT the GPU experiment runner."""
import argparse
import json
from pathlib import Path
import tempfile

from benchmarks.workload import load, materialize, replacements, validate
from benchmarks.full_value import FullValueDB
from revkv.native.service import NativeRevKVService

PATCH = '02bea95f98b172c610c5cb68d19ec73e4033b0a6094c2614a0ca0e623f3e6287'


def replay(family, library, cache, backend):
    workload = load(family)
    versions = materialize(workload, cache)
    counts = validate(workload, versions)
    with tempfile.TemporaryDirectory(prefix='rockskv-cpu-replay-') as directory:
        db = Path(directory)/'replay.db'
        manager = (NativeRevKVService.open(db, library_path=library.resolve(), expected_patch_sha256=PATCH)
                   if backend=='native' else FullValueDB(library, db, create=True))
        with manager as service:
            states = {}
            for e in workload['events']:
                doc, depth = e['document'], e['depth']
                target = versions[doc][depth]
                if e['kind'] == 'UPDATE':
                    if backend == 'ordinary':
                        if depth == 0:
                            service.put(doc, 1, target)
                        else:
                            t = workload['documents'][doc]['transitions'][depth-1].copy()
                            t['edits'] = [dict(h, replacement_hex=v.hex()) for h,v in replacements(t, target)]
                            service.apply(doc, depth, t)
                    elif depth == 0:
                        states[doc] = service.create('frozen-cpu', doc, target.decode(), e['event_id'])
                    else:
                        prior = states[doc]
                        old = versions[doc][depth-1]
                        t = workload['documents'][doc]['transitions'][depth-1]
                        hunks = [dict(start_byte=h['start_byte'], end_byte=h['end_byte'],
                                      expected_old=old[h['start_byte']:h['end_byte']], replacement=v)
                                 for h,v in replacements(t, target)]
                        states[doc] = service.patch_multi('frozen-cpu', doc, prior['revision'], e['event_id'], hunks,
                            expected_epoch=prior['document_epoch'], expected_generation=prior['generation'],
                            expected_content_sha256=t['old_sha256'], result_content_sha256=t['new_sha256'])
                if e['kind'] in {'QUERY','UPDATE'}:
                    if backend == 'ordinary':
                        revision, content = service.get(doc)
                    else:
                        actual = service.get('frozen-cpu', doc)
                        revision, content = actual['revision'],actual['content_utf8'].encode()
                    if revision != depth+1 or content != target:
                        raise AssertionError('Native/ordinary exact bytes or Revision mismatch')
            # Candidate markers are scheduling evidence, never forced maintenance.
    return dict(family=family, backend=backend, events=counts, gpu_requests=0,
                scope='CPU_EXACT_DOCUMENT_REPLAY_WITHOUT_MODEL_CACHE_OR_POLICY_TIMING')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--family', choices=['system','selector'], required=True)
    p.add_argument('--library', type=Path, required=True)
    p.add_argument('--cache', type=Path)
    p.add_argument('--backend', choices=['native','ordinary'], default='native')
    a = p.parse_args()
    print(json.dumps(replay(a.family,a.library,a.cache,a.backend)))


if __name__ == '__main__':
    main()
