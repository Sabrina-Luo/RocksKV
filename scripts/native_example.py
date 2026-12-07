#!/usr/bin/env python3
"""Exercise real Native storage on CPU; no inference or Python document fallback."""
import argparse
from pathlib import Path
import tempfile
import uuid

from revkv.native.service import NativeRevKVService

PATCH = '02bea95f98b172c610c5cb68d19ec73e4033b0a6094c2614a0ca0e623f3e6287'


def exercise(database, library):
    options = dict(library_path=library.resolve(), expected_patch_sha256=PATCH)
    key = 'example-' + uuid.uuid4().hex
    with NativeRevKVService.open(database, **options) as service:
        initial = service.create('artifact', key, 'Runtime: 10 hours.\n', 'create')
        updated = service.patch('artifact', key, initial['revision'], 'update', '12',
                                start_byte=9, end_byte=11, expected_epoch=initial['document_epoch'],
                                expected_generation=initial['generation'])
        current = service.get('artifact', key)
        assert current['content_utf8'] == 'Runtime: 12 hours.\n'
        assert current['revision'] == 2
        service.compact('artifact', key, 'rebase', expected_epoch=current['document_epoch'],
                        expected_generation=current['generation'], expected_revision=current['revision'])
        rebased = service.get('artifact', key)
        assert rebased['generation'] == current['generation'] + 1
        assert rebased['revision'] == current['revision']
        assert rebased['content_utf8'] == current['content_utf8']
        assert rebased['sha256'] == current['sha256']
    with NativeRevKVService.open(database, **options) as service:
        reopened = service.get('artifact', key)
        assert reopened['content_utf8'] == 'Runtime: 12 hours.\n'
        assert all(reopened[k] == rebased[k] for k in ('revision','generation','sha256'))
    print('PASS: real Native create → patch → exact get → CAS rebase → reopen; GPU requests: 0')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--db', type=Path)
    args = parser.parse_args()
    if args.db:
        exercise(args.db, args.library)
    else:
        with tempfile.TemporaryDirectory(prefix='rockskv-example-') as directory:
            exercise(Path(directory) / 'document.db', args.library)
