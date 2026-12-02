"""Stage 3 - specialised and hybrid (BM25 + dense FAISS) retrievers."""
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever

try:  # import path differs between LangChain versions
    from langchain.retrievers import EnsembleRetriever
except ImportError:  # pragma: no cover
    from langchain_community.retrievers.ensemble import EnsembleRetriever

from src import config


def load_vector_db(path, embedding_model):
    return FAISS.load_local(
        path, embedding_model, allow_dangerous_deserialization=True
    )


def split_documents(vector_db):
    """Return (case_law_docs, statute_docs) from a combined FAISS store."""
    docs = list(vector_db.docstore._dict.values())
    case_docs = [d for d in docs if d.metadata.get("source_type") == "indian_case_law"]
    legal_docs = [d for d in docs if d.metadata.get("source_type") == "vidhaan"]
    return case_docs, legal_docs


def build_hybrid_retriever(docs, vector_db, k=config.TOP_K):
    """BM25 catches exact terms (section numbers, case names); dense search
    catches paraphrased / conceptual queries."""
    bm25 = BM25Retriever.from_documents(docs)
    bm25.k = k
    dense = vector_db.as_retriever(search_kwargs={"k": k})
    return EnsembleRetriever(
        retrievers=[bm25, dense], weights=config.HYBRID_WEIGHTS
    )
