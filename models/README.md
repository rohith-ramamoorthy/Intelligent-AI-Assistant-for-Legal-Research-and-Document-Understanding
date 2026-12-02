# Models and Index Artifacts

Model weights and vector indexes are **not committed** (see `.gitignore`).

## Models (downloaded from Hugging Face at runtime)

| Role | Model |
|---|---|
| Embeddings | [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3) |
| Generator LLM | [`Qwen/Qwen2.5-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct), 4-bit NF4 quantization |

## FAISS index

Built by `python -m src.build_index`:

| File | Approx. size | Description |
|---|---|---|
| `index.faiss` | 117 MB | Dense vectors (BGE-M3, normalised) |
| `index.pkl` | 12 MB | Document store and metadata |

Zipped, the index is about 110 MB, too large for a normal Git commit.

**Download link:** _add your Google Drive / Hugging Face link here_

Extract it and set `LEGAL_RAG_BASE` (see `src/config.py`) to the folder that contains `FAISS_Legal_Index/`.
