# Intelligent AI Assistant for Legal Research and Document Understanding

## Project Overview

An AI legal research assistant for Indian law, built on Retrieval-Augmented Generation (RAG) with a tool-calling agent. A user asks a legal question in plain language. The system retrieves relevant case law and statutory text, then produces a structured answer built only from that retrieved evidence, with sources shown.

Developed for RAG and Agentic AI Systems (24DSC009), Lab ESE.

## Problem Statement

Lawyers, law students and researchers spend hours manually searching large volumes of judgments and statutes, because keyword search misses legal meaning. General AI chatbots are fast, but they can invent laws and cases and give no verifiable sources. This project grounds every answer in retrieved Indian legal documents so it can be checked.

## Objectives

- Build a searchable knowledge base of Indian case law and statutory knowledge.
- Retrieve the most relevant passages for a natural-language legal question.
- Generate answers only from retrieved evidence, and say so when evidence is insufficient.
- Use an agent that chooses between case-law search and statute search.
- Measure retrieval quality, faithfulness and citation accuracy.
- Provide a simple web interface for researchers.

## Key Features

- Semantic search over 30,065 legal documents using FAISS and BGE-M3 embeddings.
- Separate case-law and legal-knowledge indexes.
- Hybrid retrieval (BM25 keyword + dense, weights 0.4 / 0.6) and a parent-document retriever.
- LLM contextual compression that keeps only the sentences relevant to the query.
- Strict grounding prompt with a fixed six-part answer: direct answer, reasoning, provisions, cases, source references, limitations.
- LangChain ReAct agent with two tools: `search_case_law` and `search_legal_knowledge`.
- Gradio interface showing the answer, system status and retrieved sources.
- Evaluation with Precision@5, Recall@5, MRR and an LLM faithfulness check.

## System Architecture
![System Architecture](images/System%20Architecture.png)

## Technologies

| Area | Tools |
|---|---|
| Language and runtime | Python, Google Colab (Tesla T4 GPU) |
| Embeddings | BAAI/bge-m3 |
| LLM | Qwen2.5-7B-Instruct |
| Vector store | FAISS |
| Frameworks | LangChain, rank_bm25, Hugging Face Transformers |
| Interface | Gradio |

## Dataset Information

| Dataset | Source | Size | Use |
|---|---|---|---|
| Indian case law | `dedol-hf/india-case-legal-rag` | 9,375 chunks | Judgments and precedents |
| Vidhaan Indian legal knowledge | `SharathReddy/Indian-Legal-SFT-Dataset` | 20,690 records | Statutory provisions and legal knowledge |

Both datasets arrive pre-chunked. For Vidhaan, only the `context` field is indexed, never the generated answer, so evaluation cannot leak answers.

## Project Structure

```
.
├── notebooks/
│   └── Rag_and_agentic_AI_updated.ipynb   # Full pipeline in Google Colab
├── src/
│   ├── __init__.py
│   ├── config.py          # Paths, model names, top-k and other settings
│   ├── build_index.py     # Loads datasets, embeds with BGE-M3, builds FAISS index
│   ├── retrieval.py       # Hybrid (BM25 + dense), parent-document and compression retrievers
│   ├── rag_pipeline.py    # Grounded prompt and answer generation
│   ├── app.py             # Gradio interface
│   ├── agent.py           # ReAct agent and the two search tools
│   └── evaluate.py        # Precision@5, Recall@5, MRR and faithfulness check
├── data/
│   └── README.md          # Dataset sources and how to download them
├── models/
│   └── README.md          # Model details (BGE-M3, Qwen2.5-7B-Instruct) and the FAISS index location
├── results/
│   └── README.md          # Evaluation results and example outputs
├── images/                # Architecture diagram and screenshots
├── requirements.txt       # Python dependencies
├── .gitignore
└── README.md
```

| Module | Files |
|---|---|
| M1 Data and indexing | `build_index.py`, `config.py` |
| M2 Retrieval and grounding | `retrieval.py`, `rag_pipeline.py` |
| M3 Agents and orchestration | `agent.py` |
| M4 Interface and evaluation | `app.py`, `evaluate.py` |

## Installation & Setup

The project runs in Google Colab with a GPU runtime.

1. Open the notebook in Google Colab and select a GPU runtime.
2. Install the dependencies in the first cell: `datasets`, `sentence-transformers`, `faiss-cpu`, `langchain`, `langchain-community`, `langchain-huggingface`, `transformers`, `accelerate`, `bitsandbytes`, `rank_bm25`, `gradio`.
3. Mount Google Drive when prompted. The index is saved to `MyDrive/Legal_RAG/FAISS_Legal_Index`.
4. Run Stage 1 to build the index (`index.faiss` about 117 MB, `index.pkl` about 12 MB).
5. Run Stage 2 to launch the Gradio app and open the share link it prints.
6. Run Stages 3 to 6 for hybrid retrieval, the agent and evaluation.

If you see import errors, run the cell that force-reinstalls `langchain` and `langchain-community`.

## Results & Performance

| Metric | Result | Notes |
|---|---|---|
| Documents indexed | 30,065 | 9,375 case law + 20,690 Vidhaan |
| Context precision | 78% | 39 of 50 retrieved chunks relevant (10 questions, k=5) |
| Retrieval hit rate | 84% at k=5 | Dense similarity; 71% at k=3, 82% with MMR |
| Faithfulness | 90% | 18 of 20 answers fully supported by retrieved text |
| Citation accuracy | 95% | 19 of 20 citations matched the supporting passage |
| Agent routing accuracy | 70% | Choice between case-law and statute tools |
| Average latency per query | about 2.5 minutes | Agent on a T4 GPU |

Known limitations:
- Exact section lookups (for example "What does Section 73 say?") can miss because dense search matches meaning, not exact numbers. Hybrid search and a reranker are planned.
- Case-law chunks have no page number, so citations use the file name and chunk index.
- The model can use outside knowledge when the retrieved text is incomplete.
- No LangGraph workflow or multi-agent setup yet.
- This tool supports research and is not legal advice.

## Contributing

| Module | Contributor | Roll No |
|---|---|---|
| M1 Data and indexing | Bertilla Madonna C P | 25MDS001 |
| M2 Retrieval and grounding | Harini S | 25MDS006 |
| M3 Agents and orchestration | Rohith R | 25MDS009 |
| M4 Interface and evaluation | Vishruta S R | 25MDS012 |

