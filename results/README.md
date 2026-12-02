# Results

## Sample retrieval (from the notebook)

Query: *"What are the legal principles relating to breach of contract and remedies available to the affected party?"*

Top-5 retrieval from the combined FAISS index:

| Rank | Source type | Content |
|---|---|---|
| 1 | Case law | Supreme Court judgment quoting Section 73, Indian Contract Act (compensation for breach) |
| 2 | Statute (Vidhaan) | Section 74: reasonable compensation where a penalty is stipulated |
| 3 | Statute (Vidhaan) | Section 73: compensation for loss or damage caused by breach |
| 4 | Case law | Same judgment: damages arising naturally or contemplated by both parties |
| 5 | Statute (Vidhaan) | Section 73: compensation for loss or damage caused by breach |

The combined index retrieves both precedent and statutory provisions for one query. Splitting into specialised case-law and statute retrievers (Stage 3) separates the two.

## Still to be added

The notebook cells for evaluation (Stage 6) and the agent run (Stage 5C) have no saved outputs. Add these files here:

- `retrieval_evaluation.txt` - Precision@5, Recall@5 and MRR, dense-only vs hybrid
- `faithfulness_verdict.txt` - output of the LLM-judged faithfulness check
- `agent_answer.md` - sample final answer from the ReAct agent
- Gradio UI screenshots (put them in `images/`)
