#!/usr/bin/env python3
"""Real Native projections and Selector; no tokenizer, model or cache engine."""
import argparse
import json
from pathlib import Path
import tempfile

from revkv.native.service import NativeRevKVService

PATCH = '02bea95f98b172c610c5cb68d19ec73e4033b0a6094c2614a0ca0e623f3e6287'


def exercise(directory, library):
    rows = []
    with NativeRevKVService.open(Path(directory) / 'representations.db',
            library_path=library, expected_patch_sha256=PATCH,
            natural_compaction_on_patch=False) as service:
        text = ('# Operations\n\nControlled region 11. The inspection interval is 30 minutes.\n\n'
                + ''.join(f'Background paragraph {i:03d}. Stable reference material.\n' for i in range(250)))
        service.create('example', 'manual', text, 'create')

        def replace(old, new, request_id):
            current = service.get('example', 'manual')
            start = len(current['content_utf8'][:current['content_utf8'].index(old)].encode())
            service.patch('example', 'manual', current['revision'], request_id, new,
                start_byte=start, end_byte=start+len(old.encode()),
                expected_epoch=current['document_epoch'], expected_generation=current['generation'])

        def report(label, question):
            bundle = service.store.get_projection_bundle('example', 'manual')
            representations = bundle['representations']
            ordered = representations['ORDERED']['view']
            base, patches = service._model_material(ordered)
            decision = service._cheap_geometry_view_trace(
                ordered_view=ordered, folded_v2=representations['FOLDED_UPDATES_V2'],
                full_latest=representations['FULL_LATEST'], base_text=base,
                ordered_patches_text=patches, business_question=question,
                question_boundary_known=True, cache_aware=True,
                recent_observation=None, cost_calibration=None)
            row = {'case':label, 'source':bundle['identity'],
                   'native_folded_status':representations['FOLDED_UPDATES_V2']['status'],
                   'native_geometry':representations['FOLDED_UPDATES_V2'].get('summary'),
                   'selector':{name:decision.get(name) for name in
                       ('selected_view','selection_reason','quality_gate','cost_stage')},
                   'input_scope':'REAL_NATIVE_GEOMETRY; CACHE_UNKNOWN; DEFAULT_ALGORITHM_COST_INPUTS',
                   'GPU_measurements':False}
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False))

        question = 'What is the inspection interval for controlled region 11?'
        replace('30 minutes', '35 minutes', 'small-edit')
        report('small local edit', question)
        replace('35 minutes', '40 minutes', 'repeat-edit')
        report('repeated overwrite', question)
        replace('40 minutes', '', 'delete-value')
        report('delete / locator risk', question)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='rockskv-representations-') as directory:
        exercise(directory, args.library.resolve())
