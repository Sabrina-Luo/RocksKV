# Third-party notices

The RocksKV project license is pending author/advisor decision. This repository grants no new project-wide open-source license.

- RocksDB: exact upstream commit and 19 RocksKV patches are pinned under `native/rocksdb`. The upstream archive is downloaded separately. Its Apache-2.0 and GPLv2 texts are retained under `docs/licenses`; Copyright Facebook/Meta and contributors.
- The selected historical QA/results refer to Node.js streams (Joyent/Node contributors, MIT) and NVIDIA TensorRT-LLM documentation (NVIDIA/contributors, repository terms), curated by Version-RAG (Kajaluxan Mathitharan and contributors, CC BY 4.0 for curation; underlying content keeps upstream terms). Original attribution/license texts are retained under `docs/licenses`. The Selector document-history corpus is fetched separately; the frozen curation and attribution are retained.
- The complete-system workload includes public eCFR regulatory text, etcd configuration documentation (CC BY 4.0 for documentation), Prometheus documentation (Apache-2.0), and the previously CC0-dedicated controlled addenda. See [dataset attribution and pinned licenses](datasets/README.md). No raw request payload logs or server proofs are redistributed.

DaseR is not included. No private engine source, patch, HTTP adapter, wire protocol, deployment, runtime proof or dependency archive is redistributed. RocksKV's local Owner, identity and lifecycle interfaces remain; `external_dependency.py` only preserves RocksKV errors and explicitly rejects calls to the missing dependency.
