"""Stages 4-5 - contextual compression, tools and the ReAct legal research agent."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

from langchain.agents import AgentExecutor, create_react_agent
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import tool
from langchain_huggingface import HuggingFacePipeline

from src import config

REACT_PROMPT = PromptTemplate.from_template(
    """You are a careful legal research assistant for Indian law.
Answer the question ONLY using evidence returned by your tools.
Never invent cases, sections, or citations. If evidence is
insufficient, say so explicitly.

You have access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: reason about what to do next
Action: the action to take, must be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat)
Thought: I now know the final answer
Final Answer: the final structured answer with:
1. Legal Issue
2. Relevant Evidence (case law and/or statute)
3. Key Findings
4. Conclusion
5. Limitations

Begin!

Question: {input}
Thought:{agent_scratchpad}"""
)


def load_llm_pipeline():
    """fp16 text-generation pipeline (used for compression and the agent)."""
    tokenizer = AutoTokenizer.from_pretrained(config.LLM_MODEL, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        config.LLM_MODEL,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    return pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=512,
        do_sample=False,
        return_full_text=False,
    )


def _format_and_dedupe(docs, max_sources=5):
    output, seen = [], set()
    for doc in docs:
        source = doc.metadata.get("source", "Unknown")
        if source in seen:
            continue
        seen.add(source)
        output.append(f"SOURCE: {source}\n{doc.page_content}")
        if len(output) >= max_sources:
            break
    return "\n\n---\n\n".join(output) if output else "No relevant evidence found."


def build_agent(llm_pipeline, case_hybrid_retriever, legal_hybrid_retriever):
    """Wrap hybrid retrievers with LLM compression, expose them as tools and
    return (AgentExecutor, tools)."""
    langchain_llm = HuggingFacePipeline(pipeline=llm_pipeline)
    compressor = LLMChainExtractor.from_llm(langchain_llm)

    case_compressed = ContextualCompressionRetriever(
        base_compressor=compressor, base_retriever=case_hybrid_retriever
    )
    legal_compressed = ContextualCompressionRetriever(
        base_compressor=compressor, base_retriever=legal_hybrid_retriever
    )

    @tool
    def search_case_law(query: str) -> str:
        """Search Indian case-law precedents using hybrid retrieval
        (BM25 + dense) with contextual compression. Use this for questions
        about judgments, precedents, or how courts have interpreted a legal issue."""
        return _format_and_dedupe(case_compressed.invoke(query))

    @tool
    def search_legal_knowledge(query: str) -> str:
        """Search Indian statutory / legal-knowledge context (Vidhaan dataset)
        using hybrid retrieval with contextual compression. Use this for
        questions about statutory provisions, sections, or general legal
        definitions rather than case precedent."""
        return _format_and_dedupe(legal_compressed.invoke(query))

    tools = [search_case_law, search_legal_knowledge]
    agent = create_react_agent(llm=langchain_llm, tools=tools, prompt=REACT_PROMPT)
    executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=6,
    )
    return executor, tools
