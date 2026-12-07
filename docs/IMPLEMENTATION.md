# Implementation guide

This guide maps the manuscript's four components to real source and CPU checks. The final configured path is distinguished from supporting compatibility policies and the unreleased execution boundary.

## Incremental Document Storage

Start with [Native C++](../native/revkv_document.cc), [headers](../native/include/rocksdb), [NativeABI](../src/revkv/native/abi.py) and [NativeDocumentStore](../src/revkv/native/store.py).

- `DocumentState` contains document epoch, Generation, Revision, Base revision, latest hash, stable Base and ordered Patches. `ApplyPatch` checks expected identity and byte ranges; `ApplyCompoundPatches` / `ApplyCompoundToContent` validate multi-hunk updates against one source snapshot and commit one Revision.
- `MaterializeForApply` and the merge/projection paths recover exact latest bytes. Regular physical compaction preserves semantic Base/Patch history. Logical Rebase renews the Base and Generation while preserving latest content, SHA and Revision.
- `FullMergeForCompaction` implements compaction-side materialization, subject to input-completeness, snapshot-safety and source-identity checks. It is not an unrelated post-compaction Put.
- `PatchDocumentMulti`, `GetInferenceView` and the Native Rebase/C ABI entry points connect updates and reads. Replay records, publication, Owner records and Outbox use Native column families and shared write batches; publication/Owner indexes avoid scanning all history.
- `NativeABI` verifies the loaded library's ABI/patch identity. `NativeDocumentStore` calls the real shared library; it is not a Python document-store fallback.

[ROCKSDB.lock.json](../native/rocksdb/ROCKSDB.lock.json), [PATCHSET](../native/rocksdb/PATCHSET) and [build_native_rocksdb.sh](../scripts/build_native_rocksdb.sh) pin the upstream archive and all 19 patches. The build verifies the archive, each patch and final source manifest, and compares the readable C++/headers to the patched source.

| Patches | Functionality |
| --- | --- |
| 01–03 | Document/compaction integration, Native Owner Ledger/atomic Outbox, crash hook |
| 04–07 | Natural Rebase intents, legacy-writer fencing, physical/semantic distinction, durable idempotency |
| 08–11 | Single-pass projections, matched-SST test control, compound revisions, verified Folded fallback |
| 12–14 | Current-authoritative Folded rendering, complete context for large folds, interval-map derivation |
| 15–17 | Lightweight metadata, source-bound plan arming, validated merge-text reuse |
| 18–19 | Indexed publications/ledger and exact Owner artifact lookup |

Tests: [integration](../tests/test_native_integration.py), [faults](../tests/test_native_faults.py), [projections](../tests/test_native_latest_blocks.py), [Owner migration](../tests/test_native_owner_migration.py).

## Inference-Aware Document Retrieval

One authoritative Native snapshot derives Full, Ordered and Folded. Full supplies latest bytes; Ordered retains Base plus committed after-only changes in Revision order; Folded collapses current effective Base intervals. `BuildFoldedUpdates` must reconstruct Native latest byte for byte. Unreliable geometry or source binding cannot authorize a partial current fact.

In [representation_selector.py](../src/revkv/native/representation_selector.py):

- `analyze_question_source_locator`, `analyze_query_binding` and `resolve_question_contract` inspect authenticated edit locations and the actual business question separately from answer-protocol instructions.
- `plan_preview_candidates` screens candidates. `select_request_view_cheap` implements geometry rules; `select_request_view_cache_aware` combines eligibility with estimated costs, past observations and hysteresis. Unknown cache state is not an observed hit.
- Small early edits can favor Ordered; verified overwrite compression can favor Folded. Full is the safe fallback. A cheaper estimate never bypasses quality, context or authority checks.
- `select_request_view` and `select_request_view_v39_exact` remain exact-preview/compatibility paths. The latter requires unreleased runtime preview inputs; it is not the final configured default.

In [NativeRevKVService](../src/revkv/native/service.py), `_projection_material`, `_model_material`, `_cheap_geometry_view_trace` and `analyze` connect Native projection, binding, selection and preparation of the selected representation. Prepared-source reuse is opt-in and bound to the source identity. `preview_representation_selector` does not implement the withheld model-side renderer.

[quality_protocol.py](../src/revkv/native/quality_protocol.py) defines answer contracts/scoring; [product/prompt.py](../src/revkv/product/prompt.py) contains RocksKV preparation types; [cost_snapshot.py](../src/revkv/native/cost_snapshot.py) builds inspectable accounting snapshots without asserting unknown residency.

[representation_example.py](../scripts/representation_example.py) runs real Native small edits, repeated overwrite and delete/locator-risk inputs. It prints candidates, eligibility, reasons, selection and geometry. Cache state is unknown and costs use the uncalibrated algorithm fallback; no tokenization or GPU measurement is claimed. [Selector tests](../tests/test_representation_selector.py) additionally exercise controlled cache/cost inputs.

## Document-Aware KV Cache Engine

- [r2/identity.py](../src/revkv/r2/identity.py), [r2/keys.py](../src/revkv/r2/keys.py) and [runtime_compat.py](../src/revkv/native/runtime_compat.py) define exact prefix and model/tokenizer/representation compatibility. Model name alone is insufficient.
- `CacheTaskIdentity` / `CacheTaskManager` in [tasks.py](../src/revkv/native/tasks.py) bind pending/running/retiring work to document epoch, Generation, compute signature and physical cache incarnation.
- `OwnerLedger` in [owners.py](../src/revkv/native/owners.py) supplies durable local records, `artifact_scope`, `artifact_records`, indexed reads and guarded `_mutate_exact_owner`. Native is authoritative; sidecar migration remains for durable-format compatibility.
- `SelectiveExternalAdmission.decide` / `.observe` in [selective_admission.py](../src/revkv/native/selective_admission.py) implement reuse-qualified V5 admission from past accesses. Logical eligibility is distinct from actual transfer acceptance.
- Service methods `_identity_for_representation`, `_folded_stable_base_identity`, `_ensure_cache_identity_for_build`, `_reconcile_owner_ledger`, `_reconcile_native_outbox`, `_retirement_attempt` and `prepare_cache` connect identities, leases, fencing and retirement. CPU publication does not wait for GPU construction.

These are RocksKV-owned management mechanisms. The complete system uses GPU prefix caching, DRAM and SSD, but the physical connector/data plane and private HTTP protocol are absent. [external_dependency.py](../src/revkv/native/external_dependency.py) only retains errors and rejects missing operations. [Boundary tests](../tests/test_dependency_boundary.py) verify that it cannot silently start a partial runtime or fake inference.

## Adaptive Maintenance: final path

`ConfiguredNativeRevKVService` in [configured_service.py](../src/revkv/native/configured_service.py) is the final product integration. It preserves Native durability and serializes configured operations. `create`, `patch`, `patch_multi` and `save_document` advance state only after successful business commits; `analyze` consults runtime observations and the final controller at the legal query boundary. Failed writes and idempotent replays do not add business age.

`RevisionController` in [maintenance_controller.py](../src/revkv/native/maintenance_controller.py) is the final decision engine:

1. `commit` closes the preceding interval only after a new committed Revision; `completed` accepts source-bound completed query receipts. Future schedules and answers are not inputs.
2. `interval_qualification` checks the calibrated completed-interval family. `decide` also checks Native authority, current geometry, past pressure and age coverage.
3. `integer_period` computes the least integer from growth lower and maintenance-cost upper bounds. The supplied historical numbers yield conservative period 38; no document/event name determines it. Qualified economic due and independently confirmed Metric action are OR branches.
4. `begin`, `published` and `validate_published` distinguish attempted maintenance from byte-verified publication. Only success resets age and invalidates old-generation evidence. Failed CAS preserves committed age.

`adaptive_decision` in [metric_maintenance.py](../src/revkv/native/metric_maintenance.py) reads Native geometry and completed receipts, checking age, effective edit/Base ratio, conservative pressure and the Folded oracle. The controller confirms consecutive qualifying query boundaries.

[policy_config.py](../src/revkv/native/policy_config.py) validates policy/calibration applicability. [policy_runtime.py](../src/revkv/native/policy_runtime.py) retains accounting logic but rejects the omitted private telemetry binding. [maintenance.json](../configs/maintenance.json) contains historical numeric proxy/domain inputs, not runtime approval or a universally qualified full-cycle model.

[maintenance_example.py](../scripts/maintenance_example.py) combines those unchanged numbers with real Native state and **controlled CPU query/cache inputs**. It demonstrates KEEP, economic Rebase, Metric confirmation/fallback, stale CAS and publication reset. It creates no calibration profile, GPU identity proof or physical cache. The full configured runtime remains unavailable without genuine private materials.

### Supporting compatibility policies

- [access_aware_rebase.py](../src/revkv/native/access_aware_rebase.py) supplies `Source`, used by the final controller and directly imported by Metric and the configured service; earlier pricing helpers remain for compatibility.
- [generalized_rebase_policy.py](../src/revkv/native/generalized_rebase_policy.py), [ec4_policy.py](../src/revkv/native/ec4_policy.py) and [unified_policy.py](../src/revkv/native/unified_policy.py) remain referenced by service policy/compatibility branches and each other. They are not the final `RevisionController` entry and have not been deleted or rewritten.
- [live_runtime.py](../src/revkv/native/live_runtime.py) contains only the existing compatibility descriptor; no private observer/bootstrap or proof is fabricated.

## Reliability and interfaces

| Mechanism | Source / executable entry |
| --- | --- |
| Exact content, Revision/Generation, Rebase, reopen | [Native example](../scripts/native_example.py), [integration tests](../tests/test_native_integration.py) |
| Concurrent stale writers/CAS | `test_concurrent_expected_revision_allows_exactly_one_winner` in [fault tests](../tests/test_native_faults.py) |
| Idempotency and compatibility | [integration tests](../tests/test_native_integration.py), [wrapper tests](../tests/test_native_wrapper.py) |
| Natural compaction, publication/Outbox recovery | `test_crash_after_natural_install_recovers_publication_outbox_once` and `test_one_shot_snapshot_boundary_compaction_and_reopen` in [fault tests](../tests/test_native_faults.py) |
| Durable Owner migration/database isolation | [Owner tests](../tests/test_native_owner_migration.py) |
| API / unavailable inference | [HTTP app](../src/revkv/product/http.py), [runtime tests](../tests/test_review_runtime.py) |
| CLI / Python interface | [review_cli.py](../src/revkv/review_cli.py), [Native example](../scripts/native_example.py) |

The CPU CLI uses the real Native service and localhost API. HTTP starts without frontend assets or a workspace. General edit preview/save remain Native operations; Selector preview keeps its complete question contract and source fences, and delete retains confirmation and Native identity checks. Commands are in [CPU_CHECKS.md](CPU_CHECKS.md); measurement boundaries are in [results/README.md](../results/README.md).

The final configured service keeps its opt-in integration and older service defaults. Missing external execution and telemetry bindings continue to fail explicitly. Display catalogs, scenario jobs, HTML routes and runtime replay are not distributed.
