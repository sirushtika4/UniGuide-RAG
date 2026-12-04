"""Reusable Streamlit components for answers, sources and response details."""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.embeddings import DEFAULT_MODEL_NAME


def render_sources(result: dict[str, Any], *, technical_details: bool = False) -> None:
    cited = result.get("cited_sources") or []
    if cited:
        with st.expander("📚 Handbook Sources", expanded=False):
            st.caption("These are the sources cited in the generated answer.")
            for source in cited:
                source_id = source.get("source_id", "Source")
                filename = source.get("filename") or "Unknown handbook file"
                pdf_page = source.get("pdf_page_number", source.get("page_number"))
                printed_page = source.get("printed_page_number")
                st.markdown(f"**[{source_id}] {filename}**")
                st.write(f"PDF page: {pdf_page if pdf_page is not None else 'not available'}")
                st.write(
                    "Printed handbook page: "
                    + (str(printed_page) if printed_page is not None else "not identified")
                )
                if technical_details:
                    st.caption(f"Chunk ID: {source.get('chunk_id', 'not available')}")
                    similarity = source.get("cosine_similarity")
                    if similarity is not None:
                        st.caption(f"Cosine similarity (retrieval ranking): {similarity:.4f}")
                with st.expander(f"Supporting passage · {source_id}"):
                    st.write(source.get("text") or "Passage text is not available.")

def render_metrics(result: dict[str, Any]) -> None:
    times = result.get("times") or {}
    with st.expander("Response details", expanded=False):
        st.caption(f"Embedding model: {DEFAULT_MODEL_NAME}")
        st.caption(f"Generation model: {result.get('model_name') or 'not available'}")
        first, second = st.columns(2)
        first.metric("Query embedding", _seconds(times.get("query_embedding_seconds")))
        second.metric("Database retrieval", _seconds(times.get("database_retrieval_seconds")))
        first.metric("LLM generation", _seconds(times.get("llm_generation_seconds")))
        second.metric("Total response", _seconds(times.get("total_response_seconds")))
        first.metric("Retrieved chunks", str(result.get("num_retrieved_chunks", 0)))
        second.metric("Context chunks", str(result.get("num_context_chunks", 0)))
        first.metric("Cited sources", str(result.get("num_cited_sources", 0)))
        prompt_tokens = result.get("prompt_tokens")
        token_label = "Input tokens" + (" (estimated)" if result.get("prompt_tokens_estimated") else "")
        second.metric(token_label, _optional_value(prompt_tokens))
        first.metric("Output tokens", _optional_value(result.get("output_tokens")))
        if result.get("model_load_time_seconds") is not None:
            second.metric("Model load", _seconds(result["model_load_time_seconds"]))
        st.caption("Cosine similarity is a retrieval ranking value, not answer accuracy or confidence.")


def _seconds(value: Any) -> str:
    return f"{value:.2f} s" if isinstance(value, (int, float)) else "Not available"


def _optional_value(value: Any) -> str:
    return str(value) if value is not None else "Not available"
