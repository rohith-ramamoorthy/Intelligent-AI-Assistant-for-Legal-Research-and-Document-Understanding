"""Central configuration for the Indian Legal RAG assistant."""
import os

# ---------------------------------------------------------------- paths
# Large artifacts are NOT stored in git (see .gitignore). Point these to
# wherever you keep them (Google Drive in Colab, or a local folder).
BASE_DIR = os.getenv("LEGAL_RAG_BASE", "/content/drive/MyDrive/Legal_RAG")

FAISS_PATH = os.path.join(BASE_DIR, "FAISS_Legal_Index")            # combined index
CASE_FAISS_PATH = os.path.join(BASE_DIR, "FAISS_Case_Law")          # case-law only
LEGAL_FAISS_PATH = os.path.join(BASE_DIR, "FAISS_Legal_Knowledge")  # statutes only

# ---------------------------------------------------------------- models
EMBEDDING_MODEL = "BAAI/bge-m3"
LLM_MODEL = "Qwen/Qwen2.5-7B-Instruct"

# ---------------------------------------------------------------- datasets
CASE_DATASET = "dedol-hf/india-case-legal-rag"
VIDHAAN_DATASET = "SharathReddy/Indian-Legal-SFT-Dataset"

# ---------------------------------------------------------------- retrieval
TOP_K = 5
HYBRID_WEIGHTS = [0.4, 0.6]  # [BM25 (sparse), FAISS (dense)]

# ---------------------------------------------------------------- generation
MAX_INPUT_TOKENS = 12000
MAX_NEW_TOKENS = 1200
TEMPERATURE = 0.2
TOP_P = 0.9
REPETITION_PENALTY = 1.1
