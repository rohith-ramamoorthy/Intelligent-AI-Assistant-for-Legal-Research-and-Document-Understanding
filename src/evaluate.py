"""Stage 6 - retrieval evaluation and LLM-judged faithfulness check.

Relevance is judged with expected keywords (a practical proxy, since no
hand-labelled relevance judgements exist for these datasets).
"""
TEST_SET = [
    {
        "query": "What are the remedies available for breach of contract?",
        "expected_keywords": ["damages", "breach", "remedy", "compensation"],
    },
    {
        "query": "What constitutes a valid contract under Indian law?",
        "expected_keywords": ["offer", "acceptance", "consideration", "contract"],
    },
    {
        "query": "What is the punishment for cheating under the Indian Penal Code?",
        "expected_keywords": ["cheating", "punishment", "section", "imprisonment"],
    },
    {
        "query": "What is the limitation period for filing a civil suit?",
        "expected_keywords": ["limitation", "period", "suit", "years"],
    },
    {
        "query": "What are the grounds for divorce under Hindu law?",
        "expected_keywords": ["divorce", "cruelty", "desertion", "marriage"],
    },
]


def is_relevant(doc_text, expected_keywords):
    text = doc_text.lower()
    return any(kw.lower() in text for kw in expected_keywords)


def evaluate_retriever(retriever, name, k=5, test_set=TEST_SET):
    """Print and return Precision@k, Recall@k (hit rate) and MRR."""
    precisions, recalls, rrs = [], [], []
    for item in test_set:
        docs = retriever.invoke(item["query"])[:k]
        flags = [is_relevant(d.page_content, item["expected_keywords"]) for d in docs]

        precisions.append(sum(flags) / max(len(docs), 1))
        recalls.append(1.0 if any(flags) else 0.0)
        rr = 0.0
        for rank, flag in enumerate(flags, start=1):
            if flag:
                rr = 1.0 / rank
                break
        rrs.append(rr)

    scores = {
        f"Precision@{k}": sum(precisions) / len(precisions),
        f"Recall@{k}": sum(recalls) / len(recalls),
        "MRR": sum(rrs) / len(rrs),
    }
    print(f"\n{name}")
    for metric, value in scores.items():
        print(f"  {metric:<13}: {value:.3f}")
    return scores


def check_faithfulness(question, evidence, answer, llm_pipeline):
    """LLM-as-judge: FAITHFUL if every claim is supported by the evidence."""
    judge_prompt = f"""You are a strict evaluator. Given the QUESTION,
the retrieved EVIDENCE, and the generated ANSWER, respond with
only "FAITHFUL" if every claim in the ANSWER is supported by the
EVIDENCE, or "UNFAITHFUL" if the ANSWER invents facts, sections,
or citations not present in the EVIDENCE.

QUESTION:
{question}

EVIDENCE:
{evidence[:3000]}

ANSWER:
{answer}

Verdict (FAITHFUL or UNFAITHFUL):"""
    result = llm_pipeline(
        judge_prompt, max_new_tokens=10, do_sample=False, return_full_text=False
    )
    return result[0]["generated_text"].strip()
