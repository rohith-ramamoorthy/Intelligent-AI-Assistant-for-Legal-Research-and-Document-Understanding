"""Stage 2 - RAG inference: retrieve -> build numbered context -> generate."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src import config

SYSTEM_PROMPT = """
You are an AI Legal Research Assistant.

Your task is to assist with legal research using ONLY
the retrieved legal documents provided to you.

IMPORTANT RULES:

1. Use only the information contained in the retrieved context.

2. Do NOT invent:
   - laws
   - sections
   - court cases
   - legal principles
   - dates
   - citations
   - facts

3. If the retrieved documents do not contain enough
   information to answer the question, explicitly state:

   "The retrieved legal documents do not provide
   sufficient information to answer this question."

4. Explain the legal reasoning clearly.

5. Identify relevant legal provisions when they are
   explicitly present in the retrieved documents.

6. Identify relevant cases or authorities only when
   they are present in the retrieved documents.

7. Distinguish between:
   - facts
   - legal provisions
   - legal reasoning
   - interpretation

8. Do not claim that the answer is formal legal advice.

9. Whenever possible, refer to the source document
   and page number.

10. Give a concise but technically useful answer.
"""

USER_TEMPLATE = """
You are given the following retrieved legal documents:

{context}

==================================================

LEGAL RESEARCH QUESTION:

{question}

==================================================

Prepare the answer using the following structure:

## 1. Direct Answer
Give a clear answer to the legal question.

## 2. Legal Reasoning
Explain why the answer follows from the retrieved legal documents.

## 3. Relevant Legal Provisions
Mention relevant sections, provisions, statutes, rules, or principles
ONLY if they appear in the retrieved documents.

## 4. Relevant Cases / Authorities
Mention relevant cases or authorities ONLY if they appear in the
retrieved documents.

## 5. Source References
Identify which retrieved document and page support the answer.

## 6. Limitations
Explain if the retrieved documents are insufficient or if additional
legal research is required.

Do not use information outside the retrieved context.
"""


def load_llm():
    """Load Qwen2.5-7B-Instruct (4-bit NF4 on GPU, fp32 on CPU)."""
    tokenizer = AutoTokenizer.from_pretrained(config.LLM_MODEL)
    if torch.cuda.is_available():
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            config.LLM_MODEL, quantization_config=quant, device_map="auto"
        )
    else:
        print("WARNING: CUDA not available - Qwen 7B will be very slow on CPU.")
        model = AutoModelForCausalLM.from_pretrained(
            config.LLM_MODEL, torch_dtype=torch.float32
        )
    model.eval()
    return tokenizer, model


def build_context(docs):
    """Return (numbered context for the LLM, markdown source list for the UI)."""
    context_parts, source_parts = [], []
    for i, doc in enumerate(docs):
        meta = doc.metadata
        source = meta.get("source", f"Legal Document {i + 1}")
        page = meta.get("page", "N/A")
        content = doc.page_content

        context_parts.append(
            f"""
==================================================
SOURCE {i + 1}
==================================================

Document: {source}
Page: {page}

Legal Content:
{content}
"""
        )
        source_parts.append(
            f"### Source {i + 1}\n\n**Document:** {source}\n\n"
            f"**Page:** {page}\n\n**Retrieved Content:**\n\n{content}\n"
        )
    return "\n\n".join(context_parts), "\n\n".join(source_parts)


def legal_research(question, vector_db, tokenizer, model):
    """Full RAG pass. Returns (answer, sources_markdown, status)."""
    if not question or not question.strip():
        return "Please enter a legal research question.", "", ""
    question = question.strip()

    docs = vector_db.similarity_search(question, k=config.TOP_K)
    if not docs:
        return "No relevant legal documents were found.", "", ""

    context, sources = build_context(docs)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(context=context, question=question)},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(
        prompt, return_tensors="pt", truncation=True, max_length=config.MAX_INPUT_TOKENS
    )
    if torch.cuda.is_available():
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=config.MAX_NEW_TOKENS,
            temperature=config.TEMPERATURE,
            top_p=config.TOP_P,
            do_sample=True,
            repetition_penalty=config.REPETITION_PENALTY,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated = outputs[0][inputs["input_ids"].shape[1]:]
    answer = tokenizer.decode(generated, skip_special_tokens=True)
    return answer, sources, f"Retrieved {len(docs)} relevant legal chunks."
