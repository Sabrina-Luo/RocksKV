---
license: cc-by-4.0
language:
- en
pretty_name: Version-Aware RAG Corpus
size_categories:
- 1K<n<10K
task_categories:
- question-answering
- text-retrieval
tags:
- rag
- retrieval-augmented-generation
- version-aware
- software-documentation
- changelogs
- benchmark
configs:
- config_name: chunks
  data_files:
  - split: train
    path: chunks/chunks.parquet
- config_name: evaluation
  data_files:
  - split: test
    path: evaluation/evaluation_set.csv
---

# Version-Aware RAG Corpus

A multi-version software documentation corpus paired with an evaluation set for benchmarking **version-aware retrieval-augmented generation** systems. The corpus collects API documentation and changelogs across many versions of 16 popular open-source projects, enabling research on retrieval that must reason about *which version* a fact applies to.

Created as part of anonymized research on version-aware RAG.

## Repository layout

```
version-aware-rag-corpus/
├── README.md
├── corpus/                       # 882 Markdown files for indexing
│   ├── docs/<category>/<doc>/*.md
│   └── changelog/<category>/*.md
├── chunks/
│   └── chunks.parquet            # 21,052 pre-chunked passages (lossless)
└── evaluation/
    └── evaluation_set.csv        # 628 QA pairs for evaluation
```

## Corpus statistics

| Metric | Count |
|---|---:|
| Markdown files (versions) | **882** |
| Distinct documents | **50** |
| Categories (projects) | **16** |

### `corpus/docs/` — per-version API documentation (313 files)

Each `docs/<category>/<doc>/` folder holds one document snapshotted across multiple versions.

| Category | Documents | Versions |
|---|---:|---:|
| golang | 5 | 32 |
| kubernetes | 5 | 25 |
| nodejs | 5 | 44 |
| nvidia_tensorrt-llm | 5 | 92 |
| pandas | 5 | 25 |
| python | 5 | 40 |
| pytorch | 5 | 35 |
| ros2 | 5 | 20 |

### `corpus/changelog/` — per-version release notes (569 files)

Each `changelog/<category>/` folder holds the release notes for one project, one file per release.

| Collection | Versions |
|---|---:|
| docker_compose_releases | 85 |
| docker_engine_releases | 85 |
| java_jdk_releases | 29 |
| mysql_releases | 44 |
| numpy_releases | 21 |
| pandas_whatsnew | 85 |
| postgresql_releases | 83 |
| scipy_releases | 53 |
| tensorflow_releases | 33 |
| wireshark_releases | 51 |

## Pre-chunked corpus

`chunks/chunks.parquet` — **21,052 passages** produced by running a
lossless, fence-aware Markdown chunker over every file in `corpus/`. Useful
if you want a ready-to-index corpus and do not need to re-implement the
chunking step.

| Property | Value |
|---|---|
| Rows (chunks) | 21,052 |
| Source files | 882 |
| Chunker | Line-based, heading-aware soft split, code-fence aware |
| Length bounds (chars) | min 250 / soft-max 800 / hard-max 1024 |
| Lossless guarantee | `"
".join(chunks_of_file) == original` (modulo trailing newlines) |

Columns:

| Column | Type | Description |
|---|---|---|
| `chunk_id` | str | Deterministic UUIDv5 of `{document}_{version_raw}_{chunk_index}` |
| `doc_type` | str | `docs` or `changelog` |
| `category` | str | Top-level project, e.g. `python`, `golang`, `numpy` |
| `document` | str | Document family, e.g. `python_cmdline`, `numpy`, `pandas_whatsnew` |
| `version_raw` | str | Raw version suffix from the filename — *not* normalized |
| `chunk_index` | int | Zero-based chunk position within the source file |
| `text` | str | Chunk content |
| `file_path` | str | Source file path inside `corpus/` |

Note: `version_raw` is the literal filename suffix (e.g. `310`, `1.5.3`,
`humble`, `go1.22`). Normalization conventions vary per project — apply
whatever scheme your downstream task needs.

## Evaluation set

`evaluation/evaluation_set.csv` — **628 question-answer pairs**, 3 columns: `Type`, `Question`, `Answer`.

All questions are unique — duplicate questions (identical question text, including
paraphrased-answer variants) were removed, keeping the most complete answer per question.

Six question types probe different aspects of version-aware retrieval:

| Type | Count | Share | What it tests |
|---|---:|---:|---|
| Change Retrieval (e) | 137 | 21.8% | *Explicit* changes — answer is stated in a changelog |
| Version-Specific Content Retrieval | 131 | 20.9% | Fact lookup constrained to a given version |
| Content Retrieval Complex | 130 | 20.7% | Multi-hop / synthesis across passages |
| Change Retrieval (i) | 107 | 17.0% | *Implicit* changes — must be inferred by diffing two doc versions |
| Content Retrieval | 104 | 16.6% | Plain factual lookup, version-agnostic |
| Version Listing & Inquiry | 19 | 3.0% | Which versions exist / what is the latest |
| **Total** | **628** | 100% | |

### Example questions per type

- **Content Retrieval** — *"What is the purpose of node overprovisioning in a Kubernetes cluster?"*
- **Content Retrieval Complex** — *"How does the Clone function in the maps package handle nested reference types, and why might this behavior be important?"*
- **Version-Specific Content Retrieval** — *"What is the default value of the `dim_feedforward` parameter in `torch.nn.Transformer` in PyTorch version 2.5?"*
- **Version Listing & Inquiry** — *"What is the latest numpy version you know of?"*
- **Change Retrieval (i)** — *"In which Go version was the `Map.Clear` method added to the sync package?"*
- **Change Retrieval (e)** — *"What new index type was introduced in pandas 0.16.1 to support indexing with duplicates?"*

## Usage

### Load the pre-chunked corpus

```python
from datasets import load_dataset

ds = load_dataset("anonymous/version-aware-rag-corpus", name="chunks", split="train")
print(ds[0])
# {'chunk_id': '...', 'doc_type': 'docs', 'category': 'python',
#  'document': 'python_cmdline', 'version_raw': '310', 'chunk_index': 0,
#  'text': '...', 'file_path': 'corpus/docs/python/cmdline/cmdline_310.md'}
```

### Load the evaluation set with `datasets`

```python
from datasets import load_dataset

ds = load_dataset("anonymous/version-aware-rag-corpus", name="evaluation", split="test")
print(ds[0])
# {'Type': 'Content Retrieval', 'Question': '...', 'Answer': '...'}
```

### Download the corpus for indexing

```python
from huggingface_hub import snapshot_download

local_dir = snapshot_download(
    repo_id="anonymous/version-aware-rag-corpus",
    repo_type="dataset",
    allow_patterns="corpus/**",
)
# Then point your indexer at f"{local_dir}/corpus"
```

Or via CLI:
```bash
hf download anonymous/version-aware-rag-corpus --repo-type=dataset --local-dir ./vrag-corpus
```

## Sources & licensing

All Markdown content was scraped from the public documentation and release-notes pages of the respective upstream projects. Copyright and licensing of each underlying snippet remain with the original project (e.g. Python: PSF License, Go: BSD, PyTorch: BSD, Kubernetes: CC BY 4.0, etc.). The *curation, structure, evaluation set, and change annotations* are released under **CC BY 4.0**.

If you redistribute or build on the corpus, please respect each upstream project's documentation license.

## Citation

Citation withheld for anonymous review.
