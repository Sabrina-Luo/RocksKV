# CPU build and verification

These checks exercise real Native storage, the retained algorithms, and the standalone HTTP/CLI APIs. They do not execute a model, emulate a physical cache engine, approve a runtime calibration, or reproduce the GPU benchmark.

## Prerequisites

- Linux, Python 3.10+ with `venv` and pip.
- C++17 compiler, CMake 3.12+, Ninja, curl, patch, and standard core utilities including `cmp` and `sha256sum`.
- OpenSSL and zlib development headers/libraries. Typical Debian/Ubuntu package names are `build-essential`, `cmake`, `ninja-build`, `curl`, `patch`, `libssl-dev`, `zlib1g-dev`, `python3-venv` and `python3-dev`.

Validation used Python 3.10.12, GCC 12.3.0, CMake 3.28.0, Ninja 1.10.1. Eight CPU build jobs were used; the commands use four to reduce shared-machine pressure. No DaseR, vLLM, torch, GPU packages or model weights are needed.

## Build and install

From a clean checkout:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test]'
REVKV_BUILD_JOBS=4 bash scripts/build_native_rocksdb.sh
python scripts/setup_native.py
export REVKV_NATIVE_LIBRARY="$PWD/.native/indexed/librevkv_document.so"
export REVKV_NATIVE_EXPECTED_PATCH_SHA256=02bea95f98b172c610c5cb68d19ec73e4033b0a6094c2614a0ca0e623f3e6287
```

The Native build downloads the locked public RocksDB archive, checks the archive SHA256, `PATCHSET`, all 19 individual patch hashes, and the final patched source manifest before compiling. It compares the three readable C++/header files with the patched source. Missing libraries or mismatched identities fail closed; there is no alternative Python store fallback.

Default build/cache directories are `.deps/` and `.native/`. The script also accepts `REVKV_NATIVE_STATE_ROOT`, `REVKV_ROCKSDB_ARCHIVE`, `REVKV_ROCKSDB_SOURCE` and `REVKV_ROCKSDB_BUILD` for isolated paths. With a nondefault build directory, pass its emitted library path to `python scripts/setup_native.py --library <library-path>`; do not substitute a library of unknown identity. The build checks an existing source directory before reuse.

No frontend build, static assets, Node.js or npm are required. Generated databases, virtual environments, Native build products and caches are not shipped.

## Examples and full tests

```bash
python scripts/native_example.py --library "$REVKV_NATIVE_LIBRARY"
python scripts/representation_example.py --library "$REVKV_NATIVE_LIBRARY"
python scripts/maintenance_example.py --library "$REVKV_NATIVE_LIBRARY"
python -m pytest tests -q
python scripts/verify_results.py
```

The storage example performs Create → Patch → Exact GET → CAS Rebase → Reopen, checking Revision, Generation, bytes and SHA. The representation example prints real Native candidates/eligibility/selection for small edits, repeated overwrites and delete/locator risk, with unknown cache state and uncalibrated algorithm cost inputs.

The maintenance example uses the real controller, public historical numeric parameters and real Native geometry. Its query receipts and pressure observations are **controlled CPU algorithm inputs**, never GPU measurements or current runtime qualification. It computes the integer period, demonstrates a qualified KEEP followed by economic Rebase, separately confirms Metric fallback, rejects stale CAS, and resets only after real Native publication. It does not create a fake calibration profile or engine.

`verify_results.py` checks historical tables, per-round FACT/FORMAT, Rebase counts, reductions, Selector pairings, frozen dataset and result hashes, README values and original per-request scores using Python alone. This is historical result validation, not benchmark reproduction or independent physical-runtime attestation.

### Targeted mechanisms

```bash
python -m pytest tests/test_native_integration.py -q -k 'replay or compaction or fenced'
python -m pytest tests/test_native_faults.py tests/test_native_owner_migration.py -q
python -m pytest tests/test_representation_selector.py tests/test_dependency_boundary.py tests/test_review_runtime.py -q
```

These cover durable mutation replay, natural compaction, stale/concurrent writers, snapshot boundaries, atomic publication/Outbox crash recovery, Native Owner persistence/migration and database isolation, Selector eligibility/cost behavior, real HTTP writes and explicit missing-runtime failures. Fault injection remains enabled only through the existing tests.

The forward-only migration test that requires an older Native binary is retained. Without that separate prior build it is explicitly skipped; no compatibility success is claimed from the current library alone. Do not remove other failures or disable identity validation to obtain a passing run.

## HTTP, CLI and Python

```bash
rockskv serve --db artifact-data/rockskv.db --library "$REVKV_NATIVE_LIBRARY" --port 8100
```

In another activated terminal:

```bash
rockskv call health --url http://127.0.0.1:8100
```

The service binds to loopback and needs no static directory. The Python example uses `NativeRevKVService` and the same library directly. HTTP exposes real create, GET/history, patch/compound update, edit preview/save, compact, maintenance and cache operations. The source-fenced Selector preview is available at `/api/v1/selector-preview`; confirmed deletion at `/api/v1/delete` delegates to the unchanged Native service. No catalog, workspace, job replay or HTML routes are installed.

Allow loopback access when running HTTP tests in an isolated environment. Stop the owned server with Ctrl+C. Missing library or mismatched patch identity must fail startup. Inference and physical cache-status requests without the external runtime return explicit 503 errors, never fabricated answers or cache observations. The legacy `exclusive_demo` measurement value remains only for compatibility with the existing request-metrics contract; it installs no display layer.

## Frozen inputs and historical results

```bash
python -m benchmarks.workload --family system
python -m benchmarks.workload --family selector --download --cache artifact-data/selector
python -m benchmarks.replay --family system --library "$REVKV_NATIVE_LIBRARY"
python -m benchmarks.replay --family system --backend ordinary --library "$REVKV_NATIVE_LIBRARY"
python -m benchmarks.replay --family selector --cache artifact-data/selector --library "$REVKV_NATIVE_LIBRARY"
python -m benchmarks.analyze
python scripts/verify_results.py
```

The Selector download uses pinned public versions and SHA256 checks; no GPU is used. The CPU event replay is exact document verification, not inference or policy-performance reproduction. All 3,834 system FACT/FORMAT scores and 224 Selector quality categories are rechecked from neutral scientific CSV files.

## Expected limitations

The configured GPU path requires a genuine calibration profile, current runtime observation and private dependency. Those materials and the HTTP/wire telemetry/preview bindings are withheld. Loading a missing profile or requesting the external dependency fails explicitly. The distributed compatibility descriptor is a RocksKV type, not a proof. GPU rendering, tiered physical load/store and end-to-end GPU benchmark reproduction are unavailable here.

The original Native, Selector, Owner and policy algorithms, all 19 patches, and their safety checks are retained. No global policy default was changed. Third-party deprecation warnings may remain; they do not represent failed Native verification or a new performance claim. Network/proxy failures during dependency download are environment failures: repair connectivity rather than bypassing archive, patch or package integrity checks.
