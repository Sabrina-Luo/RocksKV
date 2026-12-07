# Historical evaluation evidence

These are verified projections of actual historical experiments, not a runnable GPU benchmark or new measurements. The frozen workloads and question/Gold pairs used by their schedules are provided in [datasets](../datasets/README.md). Selector full-document snapshots are downloaded separately using pinned public URLs and SHA256 checks. Raw server proofs, private runtime/configuration, and private model-side rendering or telemetry bindings are not distributed. CSV/digest validation checks consistency and retained identities; it does not by itself prove every fact about the original GPU execution.

## Workloads and setup

The complete-system study uses three public base documents with controlled business revisions: **P**, repeated overwrites, from US eCFR remittance-transfer text; **G**, growing effective changes, from etcd configuration documentation; and **Q**, mixed changes and cache competition, from Prometheus query documentation. The controlled revisions are benchmark additions, not upstream Git histories. They exercise 200 updates, 213 inference requests and 48 distinct business questions per configuration per round. The original frozen event sequence, update payloads, question/Gold pairs used by that sequence, and document identities are provided in [datasets](../datasets/README.md).

Public base sources: [eCFR historical text](https://www.ecfr.gov/api/versioner/v1/full/2020-07-21/title-12.xml?part=1005&subpart=B), [etcd configuration](https://github.com/etcd-io/website/blob/0d6e903e30ada08436ab3ae5dc10680c503b190b/content/en/docs/v3.4/op-guide/configuration.md), [Prometheus querying basics](https://github.com/prometheus/prometheus/blob/99581e6d1c89a0425232b73a663cc434e25482c4/docs/querying/basics.md). Original source attributions and controlled CC0 additions retain their terms. The three frozen system bases and original updates reconstruct all 203 versions; Selector document histories are fetched separately rather than bundled.

The independent Selector study uses the actual public histories of TensorRT-LLM Attention and Node.js Stream curated by [Version-RAG](https://github.com/Kajaluxan-Mathitharan/version-RAG): 26 versions, four independent questions and 28 request observations per configuration per round. Partial is not counted as Correct. Rebase is disabled. Necessary upstream attribution/license texts are retained in [docs/licenses](../docs/licenses).

Both studies used Qwen3-8B BF16 on one NVIDIA H800 PCIe, 32,768-token context, normal GPU prefix caching, 8 GiB host DRAM including staging and 32 GiB SSD backing storage. Actual APC allocation was 2,049 blocks × 16 tokens = 32,784 tokens; context length and the physical cache pool are different quantities. The complete-system workload uses Lazy construction, normal APC and reuse-qualified V5 external admission.

Every configuration starts with an isolated stack/database/store/namespace. Two rounds reverse **configuration execution order** while retaining the same forward **business update/query order**. No business-cache warmup or APC clearing is inserted to improve a selected result. Legitimate Full fallbacks and quality failures remain in the evidence. These are two descriptive repeats, not confidence intervals or unseen-workload generalization.

## Baselines

| Arm | Meaning |
| --- | --- |
| `b0` | Ordinary RocksDB full-value Put/Get through the same RocksDB core; Full inference, same model/cache configuration and lifecycle mechanisms. It is a complete-system baseline, not a storage-only ablation. |
| `ordered`, `folded` | Fixed requested representation with no Rebase; existing support/context guards may fall back to Full. |
| `never` | Same Selector with maintenance disabled. |
| `fixed16`, `fixed64` | Same Selector; successful-update age drives fixed Native publication. k=64 is best tested by mean total service time, not a globally optimal period. |
| `metric` | Original state/pressure Metric with consecutive-query confirmation. |
| `state` | Revision State Only: same qualification/arithmetic/safety work, with the extra economic gate removed; independent Metric retained. |
| `economic` | Final Adaptive: qualified economic due OR independently confirmed Metric, followed by Native CAS, byte checks and lifecycle settlement. |

Fixed and adaptive policies retain their original legal trigger boundaries. Rebase is counted on actual Native publication, not a candidate, attempted CAS or ordinary physical compaction. Both Adaptive and Fixed64 publish two Rebases per run. Adaptive rebases G after updates 38 and 72; Fixed64 rebases P and G after 64 updates to each document. The same Rebase count therefore does not imply the same maintenance decisions. The State Only mean total service time is 61.071 s versus Adaptive's 61.577 s; the observed ablation does **not** demonstrate an independent total-time gain from the economic gate.

## Measurement and aggregation

- **Mean TTFT:** streaming inference HTTP request start to first nonempty text output from vLLM. It excludes earlier database access, controller, Selector and prompt preparation. Application end-to-end TTFT was not directly measured. P50/P95 in per-round files are that round's request percentiles and are not averaged into pooled percentiles.
- **Total service time:** the experiment's paid business-lifecycle accounting, retaining document creation/updates, query client work, controller and actual maintenance/settlement, measured open/reopen and other charged work. It is not GPU busy time or reservation wall time. Nested profiler spans are not added again.
- **Remaining prefill:** input tokens left after actual accepted GPU APC and external-prefix reuse, summed per run. Configured capacity, stored bytes, L2 accepted tokens and physical SSD IO are different facts.
- **FACT / FORMAT:** `score_fact_exact_v1` evaluates factual equality and output-format compliance separately. FACT accepts an exact canonical value or frozen alias after the declared normalization, and additionally accepts a single terminal period only when removing it yields the canonical answer. FORMAT does not grant this exception. Across all 3,834 recorded system requests, each of the 882 FACT-correct answers that fail FORMAT is exactly the canonical answer followed by one English period, including 68/426 responses for Ordinary RocksDB + Full and 116/426 for Adaptive. These punctuation-only differences are not factual errors; the corresponding FACT counts are 424/426 and 426/426. Substrings in explanations, contradictory or stale values, and wrong units remain failures under the original scorer. See [quality_protocol.py](../src/revkv/native/quality_protocol.py). Selector histories use Correct/Partial/Incorrect source-grounded categories instead.
- **Two-round aggregation:** service time and prefill are per-run arithmetic means; mean TTFT is pooled over equal-sized rounds. FACT/FORMAT are pooled counts out of 426, while `*_per_round` retain both counts out of 213. Rebase counts retain both individual rounds. The Selector uses 56 requests per configuration across two rounds.

## Files and validation

- [system/nine_arms.csv](system/nine_arms.csv): unchanged full nine-arm summary, including State Only and FORMAT.
- [system/rounds.csv](system/rounds.csv): safe projection of all 18 actual runs, including Mean/P50/P95 and first-after-update TTFT.
- [selector/summary.csv](selector/summary.csv), [selector/runs.csv](selector/runs.csv): absolute measurements derived from the actual eight historical runs, not reverse-engineered from manuscript percentages.
- [selector/paired_quality.csv](selector/paired_quality.csv): 168 same-event pairs, comparing Selector with each fixed representation over both rounds. Answers/categories and source/prompt comparison flags are retained. In the 56 Full-versus-Selector pairs, both methods receive identical per-request quality ratings (54 Correct and 2 Partial each), not necessarily identical generated text. Reported physical-cache equivalence flags are historical observations; the public projection cannot re-attest the original physical stack.
- [selector/timing.json](selector/timing.json): actual internal decision-stage mean 3.7763368214 ms and nested geometry mean 39.30675 μs. The 67.353792125 ms Native-entry-to-infer envelope includes projection, source binding, selected preview and Owner work. These nested timers must not be summed or presented as pure complete Selector overhead.
- [manifest.json](manifest.json): hashes of retained result projections; an integrity aid, not a substitute for original execution evidence.

Run `python scripts/verify_results.py` for **historical result validation** using Python alone. It checks all nine arms, rounds, FACT/FORMAT, Rebase counts, reductions, paired quality, original request scores, dataset/result hashes and README values. This performs no new model executions.

[selector/requests.csv](selector/requests.csv) contains the 224 original historical request rows as an allowlisted projection of the formal experiment table, independent of any UI or replay container. It preserves answers, source/prompt hashes, cache-token accounting, timing and frozen scores. [system/cache_configuration.csv](system/cache_configuration.csv) preserves the 18 historical cache-capacity, actual-view and accepted-token summaries. Private profiling/transport columns are excluded. Both CSVs were compared with the previously reviewed records before removal of the display layer; all retained values are unchanged.

## Released workload and request projection

[system/requests.csv](system/requests.csv) preserves 3,834 historical request rows across nine arms and two rounds. The allowlisted projection includes answers, FACT/FORMAT, per-request inference TTFT, actual accepted tier tokens, remaining prefill and first-after-update flags. It omits raw payloads, private execution identities and transport details. `python -m benchmarks.analyze` rechecks scores against the [frozen workload](../datasets/README.md), not newly generated answers. Per-document and first-after-update TTFT can be computed by grouping these unchanged request values; blank application end-to-end TTFT was not filled with inference TTFT.
