#!/usr/bin/env python3
"""Real Native state plus the unchanged controller on controlled CPU inputs.

Query receipts and cache pressure in this example are controlled algorithm
inputs, NOT GPU measurements, runtime calibration, or production qualification.
No model, cache engine, private profile or runtime approval is constructed.
"""
import argparse
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import tempfile

from revkv.native.access_aware_rebase import Source
from revkv.native.errors import NativeConflict
from revkv.native.maintenance_controller import RevisionController, integer_period
from revkv.native.metric_maintenance import adaptive_decision
from revkv.native.service import NativeRevKVService

PATCH = '02bea95f98b172c610c5cb68d19ec73e4033b0a6094c2614a0ca0e623f3e6287'
ROOT = Path(__file__).resolve().parents[1]


def exercise(directory, library):
    parameters = json.loads((ROOT/'configs/maintenance.json').read_text())
    signature = 'CONTROLLED_CPU_ALGORITHM_INPUTS_NOT_RUNTIME_APPROVAL'
    config = dict(schema='rockskv.v464.revision-economic.v1', context_signature=signature,
        completed_intervals=4, queries_per_completed_interval=2, use_economic_gate=True,
        proxy=deepcopy(parameters['proxy']), domain=deepcopy(parameters['domain']))
    controller = RevisionController(config, signature)
    period = integer_period(0, config['proxy']['b_low'], config['proxy']['c_proxy_high'])
    print(json.dumps({'scope':__doc__, 'conservative_integer_period':period,
                      'full_GPU_runtime_qualified':False}))
    events = []
    with NativeRevKVService.open(Path(directory)/'maintenance.db', library_path=library,
            expected_patch_sha256=PATCH, natural_compaction_on_patch=False) as service:
        key = ('example', 'maintenance')
        lines = []
        for i in range(40):
            prefix = f'Record {i:02d}: '
            lines.append(prefix + chr(65+i%26)*(1599-len(prefix)) + '\n')
        text = ''.join(lines)
        assert len(text.encode()) == 64000
        service.create(*key, text, 'create')

        def source(): return Source.read(service.store.get_policy_metadata(*key))
        controller.commit(key, source())

        def receipt(s):
            return dict(source=asdict(s), selected_view=config['domain']['representation'],
                renderer_version=config['domain']['renderer'], prompt_tokens=10000,
                apc_accepted_tokens=9000, external_accepted_tokens=0, remaining_prefill_tokens=1000)

        def update(start, end, replacement, request_id):
            before = source()
            service.patch(*key, before.revision, request_id, replacement,
                start_byte=start, end_byte=end, expected_epoch=before.epoch,
                expected_generation=before.generation)
            s = source(); controller.commit(key, s, hunks=1)
            return s

        def decide(s, *, cold):
            metadata = service.store.get_policy_metadata(*key)
            observed = adaptive_decision(service, *key, s, None,
                None if cold else 0, [] if cold else [{'prompt_tokens':10000}],
                32784, capture_geometry=True)
            return controller.decide(key, s, metadata,
                metric=lambda:observed, geometry=lambda:observed)

        def show(label, decision):
            row = {'label':label, 'age':decision['business_age'],
                'action':'REBASE' if decision['action'] else 'KEEP',
                'trigger':decision['trigger_source'], 'period':decision['target_period'],
                'qualified':decision['state_qualified'],
                'qualification_failures':decision['state_qualification_failures'],
                'metric_streak':decision['metric_shadow_streak'],
                'scope':'REAL_NATIVE_STATE_AND_GEOMETRY; CONTROLLED_CPU_RECEIPTS_NOT_GPU'}
            events.append(row); print(json.dumps(row))

        def publish(s, request_id):
            controller.begin(key, s)
            service.compact(*key, request_id, expected_epoch=s.epoch,
                expected_generation=s.generation, expected_revision=s.revision)
            after = source()
            assert controller.published(key, s, after, succeeded=True)
            assert controller.states[key].age == 0
            assert after.revision == s.revision and after.sha256 == s.sha256
            assert after.generation == s.generation+1
            print(json.dumps({'publication':'REAL_NATIVE_CAS','generation':after.generation,
                              'age_reset':0,'content_sha_unchanged':True}))

        for i in range(period):
            s = update(i*1600+400, i*1600+1100, chr(97+i%26)*700, f'growth-{i}')
            decision = decide(s, cold=False)
            if s.age in (period-1, period):show(f'economic boundary {s.age}', decision)
            if s.age == period-1:
                try:
                    service.compact(*key, 'stale-rebase', expected_epoch=s.epoch,
                        expected_generation=s.generation, expected_revision=s.revision-1)
                except NativeConflict:
                    assert not controller.published(key, s, s, succeeded=False)
                    assert controller.states[key].age == period-1
                else:raise AssertionError('stale Native CAS unexpectedly succeeded')
            if s.age == period:
                assert decision['action'], decision['state_qualification_failures']
                publish(s, 'economic-publication')
            else:
                controller.completed(key, s, receipt(s));controller.completed(key, s, receipt(s))

        # Repeated large overwrites violate the growing-history family.
        # Cold pressure is a controlled CPU input; Metric itself reads Native.
        for i in range(16):
            s = update(0,48000,('x' if i%2 else 'y')*48000,f'overwrite-{i}')
            if i<15:
                controller.completed(key,s,receipt(s));controller.completed(key,s,receipt(s))
        first=decide(s,cold=True);show('Metric first qualifying boundary',first)
        assert not first['action']
        controller.completed(key,s,receipt(s))
        second=decide(s,cold=True);show('Metric confirmation / fallback',second)
        assert second['action'] and second['trigger_source']=='METRIC_FALLBACK'
        publish(s,'metric-publication')
    return events


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library',type=Path,required=True)
    args=parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='rockskv-maintenance-') as directory:
        exercise(directory,args.library.resolve())
