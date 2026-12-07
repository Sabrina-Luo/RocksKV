# Evaluation tools

The released tools validate the original frozen evaluation inputs, replay document operations on a real CPU database, and rescore recorded GPU answers. They do not launch the GPU benchmark or replace its external runtime.

| Entry | Executable scope |
| --- | --- |
| `python -m benchmarks.workload --family system` | Reconstruct all 203 frozen document versions from three bases and 200 original updates; verify the 213 query evidence spans and original event order. |
| `python -m benchmarks.workload --family selector --download --cache artifact-data/selector` | Fetch 26 pinned public documentation snapshots, check byte hashes, original edit geometry, and 28 query evidence spans. Downloaded content retains upstream terms. |
| `python -m benchmarks.replay --family system --library "$REVKV_NATIVE_LIBRARY"` | Run the frozen forward schedule against real Native storage, checking exact bytes and Revision at every update/query. No inference, cache receipts, or policy timing. |
| `python -m benchmarks.replay --family system --backend ordinary --library "$REVKV_NATIVE_LIBRARY"` | Replay the same updates through the original ordinary RocksDB full-value Put/Get baseline. |
| `python -m benchmarks.replay --family selector --cache artifact-data/selector --library "$REVKV_NATIVE_LIBRARY"` | Replay the pinned public history through real Native compound updates. |
| `python -m benchmarks.analyze` | Rescore all 3,834 system requests and 224 Selector requests from neutral CSVs, and recheck TTFT/prefill aggregation. |
| `python scripts/verify_results.py` | Validate all nine arms, rounds, Selector paired quality, dataset/result hashes, timing boundaries and README values. |

`public_qa.py`, `robust.py`, and `full_value.py` are byte-identical copies of the final engineering tree's frozen rubric helper, affine sensitivity analysis and ordinary RocksDB baseline. `scoring.py` assembles frozen public question metadata for the unchanged system scorer. `workload.py` and `replay.py` are release-facing input validation and CPU replay tools; they are not the original GPU orchestration scripts. Gold and rubrics are offline evaluation inputs, never controller or Selector features.

[Baseline definitions](../configs/benchmark.json) retain the original nine configurations, hardware-independent limits and trigger semantics. [Maintenance parameters](../configs/maintenance.json) are historical numeric inputs, not runtime qualification. Sensitivity sets in `robust.py` are descriptive bounds, not statistical confidence intervals or proof of a universally optimal period.

The original Selector, mixed-workload and product-qualification GPU runners depend on non-public execution, telemetry and deployment interfaces. Those launchers and their dependency closure are withheld. The released workload and results enable byte-level and offline scoring audits; they do not support independent end-to-end GPU experiment reproduction. Product qualification timing is not combined with the paper's complete-system results. See [measurement definitions](../results/README.md).
