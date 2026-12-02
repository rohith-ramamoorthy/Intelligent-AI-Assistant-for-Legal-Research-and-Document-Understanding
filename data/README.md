# Data

Raw datasets are **not stored in this repository**. They are downloaded automatically from Hugging Face by `src/build_index.py`.

| Dataset | Source | Size | Used for |
|---|---|---|---|
| Indian Case-Law Corpus | [`dedol-hf/india-case-legal-rag`](https://huggingface.co/datasets/dedol-hf/india-case-legal-rag) | 9,375 documents | Precedent and judicial reasoning |
| Vidhaan Indian Legal SFT | [`SharathReddy/Indian-Legal-SFT-Dataset`](https://huggingface.co/datasets/SharathReddy/Indian-Legal-SFT-Dataset) | 20,690 documents | Statutory provisions (Contract Act, IPC, CrPC, ...) |

Only the `context` field of the Vidhaan dataset is indexed; its generated responses are never retrieved.

Total indexed: **30,065 documents**.

Chunking: about 1000 characters with 200 characters of overlap (case-law chunks arrive pre-chunked from the source dataset).
