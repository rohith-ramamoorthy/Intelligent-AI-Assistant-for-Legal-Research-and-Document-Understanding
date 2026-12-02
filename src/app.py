"""Gradio interface for the Indian Legal RAG assistant.

Usage (Colab, with Drive mounted):
    from src.app import launch
    launch()
"""
import gradio as gr
import torch
from langchain_huggingface import HuggingFaceEmbeddings

from src import config
from src.rag_pipeline import legal_research, load_llm
from src.retrieval import load_vector_db


def build_demo(vector_db, tokenizer, model):
    def research_interface(question):
        return legal_research(question, vector_db, tokenizer, model)

    with gr.Blocks(title="AI Legal Research Assistant") as demo:
        gr.Markdown(
            """
            # ⚖️ AI Legal Research Assistant
            ### Retrieval-Augmented Generation for Legal Research

            Ask a legal research question and the system will retrieve
            relevant information from the legal knowledge base before
            generating an answer.
            """
        )
        gr.Markdown("---")
        question_input = gr.Textbox(
            label="🔎 Legal Research Question",
            placeholder="Example: What are the requirements for establishing negligence?",
            lines=5,
        )
        research_button = gr.Button("🔍 Research", variant="primary")
        status_output = gr.Textbox(label="System Status")
        answer_output = gr.Markdown(label="⚖️ Legal Research Result")
        with gr.Accordion("📚 Retrieved Legal Sources", open=False):
            sources_output = gr.Markdown()

        research_button.click(
            fn=research_interface,
            inputs=question_input,
            outputs=[answer_output, sources_output, status_output],
        )
        gr.Examples(
            examples=[
                ["What are the legal requirements for establishing negligence?"],
                ["What remedies are available for breach of contract?"],
                ["What are the essential elements of a valid contract?"],
            ],
            inputs=question_input,
        )
    return demo


def launch(share=True, debug=True):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embeddings = HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True},
    )
    vector_db = load_vector_db(config.FAISS_PATH, embeddings)
    tokenizer, model = load_llm()
    build_demo(vector_db, tokenizer, model).launch(share=share, debug=debug)


if __name__ == "__main__":
    launch()
