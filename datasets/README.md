# Frozen evaluation workloads

These are the original paper workloads, exported without private paths or execution identities. The forward event sequence, document bytes, edits, question text, Gold, rubric and evidence hashes are preserved. Only question/version pairs used by the final schedules are included.

## Complete-system workload

`system/workload.json` holds 203 versions of three documents: P (65), G (97), Q (41). Three initial creates and 200 successful business updates are followed by the original 213 query events. Two `MAINTENANCE_CANDIDATE` markers remain as scheduling evidence; they do not force a Rebase. Both measured rounds used this same business order; configuration execution order was reversed.

The three `*-base.md` files and the original source-snapshot edits reconstruct every frozen version exactly. Offsets are UTF-8 byte offsets in the old snapshot, ordered and disjoint; each old span and final document has its own SHA256. This compact encoding avoids distributing hundreds of redundant complete files. It is not a newly generated workload. P/G/Q use public base documents plus **controlled business revisions**, not upstream version histories. Controlled addenda retain their previously declared CC0-1.0 dedication; underlying documents keep their own terms.

| Document | Public source and attribution | Terms |
| --- | --- | --- |
| P | U.S. eCFR, title 12 part 1005 subpart B, archived 2020-07-21; extracted regulatory text with controlled additions | U.S. federal government regulatory text; controlled additions CC0-1.0 |
| G | etcd authors/contributors, configuration documentation at `0d6e903e30ada08436ab3ae5dc10680c503b190b`; controlled additions | Documentation CC BY 4.0; see [pinned LICENSE](licenses/Etcd-LICENSE.txt). Source license metadata corrected from the old generic Apache label; bytes and results unchanged. |
| Q | The Prometheus Authors, querying basics at `99581e6d1c89a0425232b73a663cc434e25482c4`; controlled additions | Apache-2.0; [license](../docs/licenses/RocksDB-Apache-2.0.txt), [upstream NOTICE](licenses/Prometheus-NOTICE.txt) |

Pinned URLs, hashes, source extraction notes and controlled geometry are in each document's `source` record. The workload changes these sources by adding the declared controlled text and updates. No change is represented as an upstream release. The bundled Prometheus NOTICE is retained unabridged; it also credits components not included in this workload.

## Selector workload

`selector/workload.json` contains the frozen 26-version manifest, original 54-event schedule (26 creates/updates, 28 queries), questions, version-specific answers, frozen source-grounded rubrics and evidence spans. Histories are Node.js streams and TensorRT-LLM attention documentation, curated by Kajaluxan Mathitharan and Version-RAG contributors at `26d3a957eb38fa41e4b72346e68cf25d0388d69e`.

The 26 full document payloads are **not bundled**. The downloader uses their pinned public URLs and verifies exact byte hashes before use. Transition metadata retains old ranges and replacement hashes/lengths; replacement bytes are recovered from the downloaded current version and verified. This avoids embedding an encoded copy of those documents. Curation is CC BY 4.0; underlying Node/NVIDIA content keeps its upstream terms. See [Version-RAG attribution](../docs/licenses/Version-RAG-README.txt), [Node license](../docs/licenses/Node-LICENSE.txt) and [TensorRT-LLM license](../docs/licenses/TensorRT-LLM-LICENSE.txt). Derived version QA is explicitly marked alongside original third-party target QA.

Run the commands in [benchmarks/README.md](../benchmarks/README.md) to verify or replay these inputs. No model weights, raw request payloads, private protocols, deployment or runtime-approval materials are included. [manifest.json](manifest.json) pins all bundled workload files.
