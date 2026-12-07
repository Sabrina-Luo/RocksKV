#!/usr/bin/env python3
"""Link an explicitly built Native library into the runner's local default layout."""
import argparse
from pathlib import Path
from revkv.native.abi import NativeABI, NativeBuildExpectation

ROOT = Path(__file__).resolve().parents[1]
PATCH = '02bea95f98b172c610c5cb68d19ec73e4033b0a6094c2614a0ca0e623f3e6287'

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path)
    args = parser.parse_args()
    candidates = list((ROOT / '.native').glob('rocksdb-build-*/librevkv_document.so'))
    if args.library is None:
        if len(candidates) != 1:
            parser.error('use --library to select exactly one successfully built library')
        args.library = candidates[0]
    library = args.library.resolve(strict=True)
    abi = NativeABI.load(library, expectation=NativeBuildExpectation(patch_sha256=PATCH))
    target = ROOT / '.native/indexed'
    target.mkdir(parents=True, exist_ok=True)
    for name in ('librevkv_document.so', 'librocksdb.so.10.4.2'):
        source = (library.parent / name).resolve(strict=True)
        destination = target / name
        if destination.exists() or destination.is_symlink():
            if destination.resolve() != source:
                parser.error('refusing to replace a different existing Native build')
        else:
            destination.symlink_to(source)
    print('PASS: Native ABI and patch identity verified; local runner links ready')
