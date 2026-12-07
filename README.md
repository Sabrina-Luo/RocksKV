# RocksKV: An Inference-Aware Key-Value Store for Evolving Documents

## Overview

Local edits to a long document can invalidate a large reusable KV prefix, causing repeated prefill computation. RocksKV co-designs document storage, inference representations, KV management, and adaptive maintenance for continuously evolving documents. It preserves a stable **Base**, records incremental **Patches**, returns exact latest documents, and selects an inference representation per request. Its Native C++ storage extends RocksDB's merge and compaction mechanisms; the system coordinates document versions with cache ownership and renewal.

RocksKV manages KV states by document and version, enabling cross-version reuse, selective cache admission, and coordinated cache renewal across GPU, DRAM, and SSD tiers.

## System Architecture

![RocksKV system architecture from the manuscript](docs/figures/architecture.png)

The architecture follows the manuscript. The four modules connect exact document storage with inference representations, version-aware cache management and durable maintenance.

## Key Features

| Paper component | Implemented mechanisms | Start reading |
| --- | --- | --- |
| **Incremental Document Storage** | Native Base/Patch persistence, exact reconstruction, epoch/Generation/Revision, compound multi-hunk revisions, compaction-integrated Rebase, atomic publication, idempotency, CAS, fencing and recovery | [Native C++](native/revkv_document.cc), [19 kernel patches](native/rocksdb/patches), [store](src/revkv/native/store.py) |
| **Inference-Aware Document Retrieval** | Full/Ordered/Folded, interval-based Folded oracle, source-aware eligibility, query localization, cache-aware cost comparison, prepared source reuse and safe Full fallback | [Selector](src/revkv/native/representation_selector.py), [service](src/revkv/native/service.py), [cost snapshots](src/revkv/native/cost_snapshot.py) |
| **Document-Aware KV Cache Engine** | Version-aware identity/isolation, document/generation ownership, selective admission, durable Owner Ledger, retirement, fencing and Native Outbox | [Owner Ledger](src/revkv/native/owners.py), [admission](src/revkv/native/selective_admission.py), [tasks](src/revkv/native/tasks.py) |
| **Adaptive Maintenance** | Cost-driven integer renewal period, applicability qualification, independent Metric fallback, committed-update transitions, CPU-first Rebase and publication-driven reset | [controller](src/revkv/native/maintenance_controller.py), [configured integration](src/revkv/native/configured_service.py), [Metric](src/revkv/native/metric_maintenance.py) |

The economic rule uses a locally calibrated proxy, `J(k) = b*(k-1)/2 + c/k`. The conservative period is the smallest positive integer satisfying `b_low*k*(k+1) >= 2*c_high`. The controller checks completed access intervals and current Native geometry before using it; Metric remains an independent fallback. Successful publication, rather than an attempted decision, resets the state. This is not a universally identified optimum for the complete nonstationary cache lifecycle.

The [implementation guide](docs/IMPLEMENTATION.md) identifies concrete functions, final execution paths, retained compatibility modules and reliability tests.

## Performance Highlights

The complete-system study used **Qwen3-8B BF16 on one NVIDIA H800 PCIe**, a 32,768-token context, GPU prefix caching, **8 GiB DRAM including staging**, and **32 GiB SSD**. Each configuration executed the same forward workload of **3 documents, 200 updates and 213 inference requests per round**, with Lazy KV construction. Two rounds reversed configuration execution order while preserving business order.

| Configuration | Mean TTFT (ms) ↓ | Total service time (s) ↓ | FACT ↑ | Remaining prefill/run ↓ | Rebases/round |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary RocksDB + Full | 290.256 | 87.234 | 424/426 | 1,254,460 | 0 |
| Selector + Best Tested Fixed (k=64) | 123.863 | 63.468 | 426/426 | 397,430 | 2 |
| Selector + Adaptive | 106.184 | 61.577 | 426/426 | 311,694 | 2 |

Compared with Ordinary RocksDB + Full, Adaptive reduces mean TTFT by **63.42%**, total service time by **29.41%**, and remaining prefill by **75.15%**. Total service time and remaining prefill are per-run means across two rounds. Mean TTFT is pooled over the equally sized rounds. FACT measures factual correctness, while FORMAT measures strict output-format compliance; both counts are pooled across the two rounds. Every baseline, FORMAT count and individual round is retained in the [full nine-arm table](results/system/nine_arms.csv) and [per-round summaries](results/system/rounds.csv).

FORMAT is 356/426 for Ordinary RocksDB + Full and 310/426 for Adaptive. Across all nine configurations, every FACT-correct answer that fails FORMAT differs from its canonical answer only by a trailing period. Despite the lower FORMAT count, factual correctness improves from 424/426 to 426/426 across two runs.

With the same Selector, Adaptive reduces total service time and mean TTFT by 7.38% and 23.11% versus NEVER, and by 2.98% and 14.27% versus the best tested fixed period. Both Adaptive and the best tested fixed policy perform two Rebases per run, but Adaptive rebases G twice (after updates 38 and 72), whereas the fixed policy rebases P and G once each (after 64 updates to each document).

The **State Only** ablation has slightly lower observed total service time (61.071 s) than Adaptive (61.577 s). It remains in the full table; these observations do not establish an independent speedup from the economic gate.

The separate Selector study used **2 public document histories, 26 versions, and 28 requests per configuration per round**. Relative to Full, the fastest tested fixed representation by total service time, Selector reduces total service time by **2.72%** and mean TTFT by **17.30%**, while preserving answer quality under the fixed scoring rules: both methods receive identical ratings on every paired request, with 54 correct and 2 partially correct answers each over two runs. Its internal decision stage averages **3.78 ms**; this excludes projection, source binding, selected preview and Owner work and is not the total request-preparation overhead. See [performance summaries](results/selector/summary.csv), [paired quality](results/selector/paired_quality.csv), and [measurement definitions](results/README.md).

**TTFT** starts at the streaming inference request and ends at the first nonempty text fragment. It excludes preceding database access, Selector and prompt preparation; it is **not application end-to-end TTFT**. Total service time includes document updates, retrieval, representation selection, prompt preparation, inference and maintenance. Two rounds are descriptive observations, not confidence intervals or a global optimum claim.

## Quick Start

Use Linux, Python **3.10+**, a C++17 compiler, CMake, Ninja, curl, patch, OpenSSL and zlib development headers. Validation used Python 3.10. No model weights or GPU packages are needed. See [CPU checks](docs/CPU_CHECKS.md) for dependencies, build paths, targeted recovery tests and troubleshooting.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test]'
REVKV_BUILD_JOBS=4 bash scripts/build_native_rocksdb.sh
python scripts/setup_native.py
export REVKV_NATIVE_LIBRARY="$PWD/.native/indexed/librevkv_document.so"
export REVKV_NATIVE_EXPECTED_PATCH_SHA256=02bea95f98b172c610c5cb68d19ec73e4033b0a6094c2614a0ca0e623f3e6287
```

The build downloads fixed public RocksDB source, verifies the archive and all 19 patches, applies them in order, verifies the final source manifest, and builds the shared library. The readable C++ and headers in `native/` are the same final sources.

```bash
python scripts/native_example.py --library "$REVKV_NATIVE_LIBRARY"
python scripts/representation_example.py --library "$REVKV_NATIVE_LIBRARY"
python scripts/maintenance_example.py --library "$REVKV_NATIVE_LIBRARY"
python -m pytest tests -q
python scripts/verify_results.py
```

These examples execute real Native storage and the unchanged algorithms. The maintenance example labels its query receipts and cache-pressure values as **controlled CPU algorithm inputs**, not GPU measurements or runtime approval. `verify_results.py` performs **historical result validation**, not GPU benchmark reproduction.

Start the Native CPU HTTP API:

```bash
rockskv serve --db artifact-data/rockskv.db --library "$REVKV_NATIVE_LIBRARY" --port 8100
```

Stop with Ctrl+C. In another terminal, `rockskv call health --url http://127.0.0.1:8100` checks the real Native service. The [Native example](scripts/native_example.py) also demonstrates the direct Python interface.

Live GPU inference and end-to-end GPU benchmark execution require the corresponding external runtime. The repository provides native document operations, representation selection, maintenance-policy verification, and historical GPU results. Missing model/cache operations fail explicitly; historical answers are never substituted for live requests.

## Implementation Guide

- **Incremental Document Storage:** `native/` and `src/revkv/native/store.py` implement Base/Patch storage, exact reads, compound revisions, compaction, CAS and recovery.
- **Inference-Aware Document Retrieval:** `representation_selector.py`, `quality_protocol.py`, `cost_snapshot.py`, `service.py` and `product/prompt.py` connect representations, source binding, eligibility and preparation.
- **Document-Aware KV Cache Engine:** `owners.py`, `tasks.py`, `r2/identity.py`, `r2/keys.py` and `selective_admission.py` implement cache identity, admission, durable ownership, retirement and fencing.
- **Adaptive Maintenance:** `maintenance_controller.py`, `metric_maintenance.py`, `configured_service.py`, `policy_config.py` and `policy_runtime.py` retain the final controller and independent Metric fallback.

The [source navigation](docs/IMPLEMENTATION.md) links concrete functions and reliability tests. `configs/` contains policy and experiment parameters. Existing `revkv` identifiers remain for API and persisted-format compatibility.

## Evaluation

The [evaluation tools](benchmarks/README.md) expose frozen workload validation, real Native/ordinary RocksDB CPU event replay, unchanged scoring and calibration helpers, and historical result checks. The [datasets](datasets/README.md) preserve the original 200-update/213-query workload and the Selector history manifest, questions and rubrics. [Experiment configurations](configs/benchmark.json), [final results and measurement definitions](results/README.md) describe all nine arms, paired quality and timing scope. GPU orchestration requires the external runtime and is not distributed; CPU replay and historical validation do not reproduce GPU measurements.

## Citation and License

See [CITATION.cff](CITATION.cff) for the manuscript authors in paper order. The manuscript is under review; no acceptance or DOI is claimed.

The project-level license remains pending author/advisor decision. Existing Native SPDX declarations, copyright and [third-party licenses](THIRD_PARTY_NOTICES.md) remain in force. No new project-wide license is granted.
