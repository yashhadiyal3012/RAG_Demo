"""Optional Streamlit UI for interactive RAG querying."""

from __future__ import annotations

import streamlit as st

from app.pipeline.rag_pipeline import RAGPipeline
from app.utils.config import configure_logging, load_config

config = load_config()
configure_logging(config.log_level)
pipeline = RAGPipeline(config)

st.set_page_config(page_title="RAG App", layout="wide")
st.title("RAG Application")
st.caption("Ask questions over your indexed local documents.")

question = st.text_input("Enter your question", "What is the main idea of this document?")
top_k = st.slider("Top K retrieval", min_value=1, max_value=10, value=config.retrieval_top_k)

if st.button("Ask"):
    try:
        result = pipeline.ask(question=question, top_k=top_k)
        st.subheader("Final Answer")
        st.write(result.answer)

        with st.expander("Retrieved Chunks"):
            for i, chunk in enumerate(result.retrieved_chunks, start=1):
                st.markdown(f"**Chunk {i}:**")
                st.write(chunk)
    except Exception as exc:  # noqa: BLE001
        st.error(str(exc))
