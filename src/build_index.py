"""Stage 1 - build the FAISS knowledge base from the two legal datasets.

Usage (Colab or local GPU):
    python -m src.build_index

Only the *context* field of the Vidhaan dataset is indexed. The generated
responses are never put into page_content, so answers cannot leak into
retrieval.
"""
import os
import shutil

from datasets import load_dataset
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from src import config


def load_case_law_documents():
    dataset = load_dataset(config.CASE_DATASET, split="train")
    docs = []
    for item in dataset:
        meta = item.get("metadata", {}) or {}
        docs.append(
            Document(
                page_content=item["text"],
                metadata={
                    "source_type": "indian_case_law",
                    "source": meta.get("source", "unknown"),
                    "chunk_index": meta.get("chunk_index", -1),
                    "total_pages": meta.get("total_pages", -1),
                },
            )
        )
    return docs


def load_vidhaan_documents():
    dataset = load_dataset(config.VIDHAAN_DATASET, split="train")
    docs = []
    for idx, item in enumerate(dataset):
        context = item["context"]
        if not context or not context.strip():
            continue
        docs.append(
            Document(
                page_content=context.strip(),
                metadata={
                    "source_type": "vidhaan",
                    "dataset": "Indian-Legal-SFT-Dataset",
                    "record_id": idx,
                    "instruction": item["instruction"],
                },
            )
        )
    return docs


def get_embedding_model(device="cuda", batch_size=16):
    return HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True, "batch_size": batch_size},
    )


def build_combined_index(device="cuda"):
    case_docs = load_case_law_documents()
    vidhaan_docs = load_vidhaan_documents()
    all_docs = case_docs + vidhaan_docs
    print(f"Case law: {len(case_docs)} | Vidhaan: {len(vidhaan_docs)} | Total: {len(all_docs)}")

    embeddings = get_embedding_model(device)
    vector_db = FAISS.from_documents(documents=all_docs, embedding=embeddings)

    os.makedirs(config.FAISS_PATH, exist_ok=True)
    vector_db.save_local(config.FAISS_PATH)
    print("Saved combined index to", config.FAISS_PATH)
    return vector_db, embeddings


def build_specialised_indexes(vector_db, embeddings):
    """Stage 3 - split the combined index into case-law and statute indexes."""
    all_docs = list(vector_db.docstore._dict.values())
    case_docs = [d for d in all_docs if d.metadata.get("source_type") == "indian_case_law"]
    legal_docs = [d for d in all_docs if d.metadata.get("source_type") == "vidhaan"]

    FAISS.from_documents(case_docs, embeddings).save_local(config.CASE_FAISS_PATH)
    FAISS.from_documents(legal_docs, embeddings).save_local(config.LEGAL_FAISS_PATH)
    print(f"Saved case-law ({len(case_docs)}) and legal-knowledge ({len(legal_docs)}) indexes")


def make_zip():
    """Create a shareable zip of the combined index."""
    zip_base = config.FAISS_PATH
    shutil.make_archive(zip_base, "zip", root_dir=config.FAISS_PATH)
    print("Zip created:", zip_base + ".zip")


if __name__ == "__main__":
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    db, emb = build_combined_index(device)
    build_specialised_indexes(db, emb)
    make_zip()
