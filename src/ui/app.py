"""Streamlit application for the session-local RuhEng AI handbook assistant."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st

from src.embeddings import DEFAULT_MODEL_NAME
from src.generation import DEFAULT_GENERATION_MODEL, GenerationConfig
from src.retrieval import DEFAULT_TOP_K
from src.ui.backend import HANDBOOK_BATCH, HANDBOOK_YEAR, RAGBackend, get_backend
from src.ui.components import render_metrics, render_sources
from src.ui.state import (
    add_question,
    add_response,
    clear_conversations,
    create_conversation,
    delete_conversation,
    export_json,
    export_markdown,
    find_turn,
    get_active_conversation,
    initialize_state,
    record_feedback,
    rename_conversation,
    replace_answer,
)
from src.ui.styles import apply_styles


ROOT = Path(__file__).resolve().parents[2]
LOGO = ROOT / "src" / "ui" / "assets" / "ruhenga_logo.svg"
SUGGESTED_QUESTIONS = (
    "How is GPA calculated?",
    "What are the minimum eligibility requirements to sit the end-semester examination?",
    "What is the minimum attendance requirement?",
    "How many credits are required to graduate?",
    "What happens if I fail a module?",
    "What is the difference between GPA and CGPA?",
)


def run_app(backend: Any | None = None) -> None:
    st.set_page_config(
        page_title="RuhEng AI – University Handbook Assistant",
        page_icon="🎓",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_styles()
    initialize_state(st.session_state)
    backend = backend or get_backend()

    settings = st.session_state["ruhenga_settings"]
    try:
        status = backend.status(settings["model"])
    except Exception:
        status = _unavailable_status(settings["model"])

    _render_sidebar(backend, status)
    _render_header()
    conversation = get_active_conversation(st.session_state)

    pending_action: tuple[str, str, str] | None = None
    if conversation["messages"]:
        for message in conversation["messages"]:
            action = _render_message(message, conversation, settings)
            if action is not None:
                pending_action = action
    else:
        _render_welcome()

    typed_question = st.chat_input("Ask a question about your engineering handbook…")
    if typed_question and typed_question.strip():
        _process_new_question(backend, conversation, typed_question, settings)
        st.rerun()
    suggestion = st.session_state.pop("ruhenga_selected_suggestion", None)
    if suggestion:
        _process_new_question(backend, conversation, suggestion, settings)
        st.rerun()
    if pending_action is not None:
        action, request_id, assistant_id = pending_action
        turn = find_turn(conversation, request_id)
        if turn is not None:
            question, _ = turn
            if action == "regenerate":
                assistant_id = add_response(conversation, request_id)
            _run_request(backend, conversation, question, request_id, assistant_id, settings)
            st.rerun()


def _render_header() -> None:
    logo_col, title_col = st.columns([0.85, 10], vertical_alignment="center")
    with logo_col:
        st.image(str(LOGO), width=62)
    with title_col:
        st.markdown('<div class="ruhenga-kicker">Your academic companion</div>', unsafe_allow_html=True)
        st.title("RuhEng AI")
        st.markdown(
            '<div class="ruhenga-subtitle">Faculty of Engineering, University of Ruhuna</div>',
            unsafe_allow_html=True,
        )
    st.caption(f"Your handbook. Your questions. Intelligent answers. · {HANDBOOK_YEAR} · {HANDBOOK_BATCH}")


def _render_welcome() -> None:
    st.markdown(
        """
        <section class="ruhenga-welcome">
          <div class="ruhenga-kicker">Handbook assistant · 25th Batch</div>
          <h2>What would you like to know?</h2>
          <p>Ask about academic regulations, examinations, GPA, graduation and student services.
          Answers use retrieved handbook passages and include source references when available.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("#### Suggested questions")
    for row_start in range(0, len(SUGGESTED_QUESTIONS), 2):
        left, right = st.columns(2)
        for column, question in zip((left, right), SUGGESTED_QUESTIONS[row_start : row_start + 2]):
            with column:
                if st.button(question, key=f"suggest-{row_start}-{question}", use_container_width=True):
                    st.session_state["ruhenga_selected_suggestion"] = question


def _render_sidebar(backend: Any, status: dict[str, Any]) -> None:
    state = st.session_state
    conversations = state["ruhenga_conversations"]
    settings = state["ruhenga_settings"]
    with st.sidebar:
        st.image(str(LOGO), width=48)
        st.markdown("### RuhEng AI")
        st.caption("Independent student project")
        st.caption("Questions are processed independently; saved chat history is a session-only UI feature.")
        if st.button("＋  New chat", type="primary", use_container_width=True, key="new-chat"):
            create_conversation(state)
            st.rerun()

        st.markdown("#### Conversations")
        recent = sorted(conversations, key=lambda item: item.get("updated_at", ""), reverse=True)
        ids = [item["id"] for item in recent]
        label_by_id = {item["id"]: item["title"] for item in recent}
        active_id = state["ruhenga_active_conversation"]
        selected_index = ids.index(active_id) if active_id in ids else 0
        selected_id = st.selectbox(
            "Recent conversations",
            options=ids,
            index=selected_index,
            format_func=lambda conversation_id: label_by_id.get(conversation_id, "New chat"),
            label_visibility="collapsed",
            key="conversation-picker-" + "-".join(ids[:8]),
        )
        state["ruhenga_active_conversation"] = selected_id
        conversation = get_active_conversation(state)

        with st.expander("Manage conversation"):
            with st.form(f"rename-form-{conversation['id']}"):
                new_title = st.text_input("Conversation title", value=conversation["title"])
                if st.form_submit_button("Rename"):
                    if rename_conversation(conversation, new_title):
                        st.rerun()
                    st.warning("Enter a non-empty title.")
            confirm_delete = st.checkbox("Confirm delete", key=f"confirm-delete-{conversation['id']}")
            if st.button(
                "Delete selected conversation",
                disabled=not confirm_delete,
                key=f"delete-{conversation['id']}",
                use_container_width=True,
            ):
                delete_conversation(state, conversation["id"])
                st.rerun()
            confirm_clear = st.checkbox("Confirm clear all history", key="confirm-clear-history")
            if st.button(
                "Clear all conversations",
                disabled=not confirm_clear,
                key="clear-history",
                use_container_width=True,
            ):
                clear_conversations(state)
                st.rerun()

        st.divider()
        st.markdown("#### Knowledge base")
        database = status.get("database", {})
        _status_line("Database", database.get("available", False))
        _status_line("Handbook collection", database.get("collection_available", False))
        st.caption(f"Collection: {status.get('collection_name', 'unavailable')}")
        st.caption(f"Indexed chunks: {database.get('count') if database.get('count') is not None else 'unavailable'}")
        st.caption(f"Handbook: {database.get('filename') or 'not identified'}")
        st.caption(f"Academic year: {HANDBOOK_YEAR} · {HANDBOOK_BATCH}")
        st.caption(f"Embedding model: {status.get('embedding_model', DEFAULT_MODEL_NAME)}")
        _status_line("Embedding model cache", status.get("embedding_available", False))
        if database.get("error"):
            st.caption(database["error"])

        st.divider()
        st.markdown("#### Local AI model")
        ollama = status.get("ollama", {})
        _status_line("Ollama server", ollama.get("available", False))
        models = ollama.get("models", [])
        _status_line("Selected model", status.get("selected_model_installed", False))
        if models:
            preferred = settings.get("model", DEFAULT_GENERATION_MODEL)
            if preferred not in models:
                preferred = DEFAULT_GENERATION_MODEL if DEFAULT_GENERATION_MODEL in models else models[0]
            model_index = models.index(preferred)
            settings["model"] = st.selectbox(
                "Installed local model",
                options=models,
                index=model_index,
                key="local-model-select",
                help="Only models already installed on the local Ollama server are listed.",
            )
        else:
            st.caption(ollama.get("error") or "No installed local models were found.")
            st.text_input("Selected model", value=settings["model"], disabled=True, key="no-local-model")

        with st.expander("Retrieval and answer settings"):
            settings["top_k"] = st.slider("Retrieved passages (Top-K)", 1, 10, int(settings["top_k"]), key="top-k")
            settings["use_min_similarity"] = st.checkbox(
                "Use minimum cosine similarity", value=bool(settings["use_min_similarity"]), key="use-threshold"
            )
            if settings["use_min_similarity"]:
                settings["min_similarity"] = st.slider(
                    "Minimum cosine similarity", -1.0, 1.0, float(settings["min_similarity"]), 0.05, key="min-similarity"
                )
            settings["exclude_toc"] = st.checkbox(
                "Exclude table-of-contents pages", value=bool(settings["exclude_toc"]), key="exclude-toc"
            )
            settings["temperature"] = st.slider(
                "Answer temperature", 0.0, 1.0, float(GenerationConfig.from_env().temperature), 0.05, key="temperature"
            )
            settings["show_context"] = st.checkbox(
                "Show retrieved context", value=bool(settings["show_context"]), key="show-context"
            )
            settings["show_metrics"] = st.checkbox(
                "Show response metrics", value=bool(settings["show_metrics"]), key="show-metrics"
            )

        if st.button("Refresh service status", key="refresh-status", use_container_width=True):
            refresh = getattr(backend, "refresh", None)
            if callable(refresh):
                refresh()
            st.rerun()

        st.divider()
        st.markdown("#### Export this conversation")
        st.caption("Downloads can contain your questions and retrieved handbook passages. Keep exported files private.")
        markdown_data = export_markdown(conversation)
        json_data = export_json(conversation)
        slug = _slug(conversation["title"])
        st.download_button(
            "Download Markdown",
            data=markdown_data,
            file_name=f"ruhenga-{slug}.conversation.md",
            mime="text/markdown",
            key=f"export-md-{conversation['id']}",
            use_container_width=True,
        )
        st.download_button(
            "Download JSON",
            data=json_data,
            file_name=f"ruhenga-{slug}.conversation.json",
            mime="application/json",
            key=f"export-json-{conversation['id']}",
            use_container_width=True,
        )
        st.caption(
            "RuhEng AI is an independent student project, not an official university service. "
            "AI-generated answers may contain errors; confirm important information with the relevant university office."
        )


def _render_message(message: dict[str, Any], conversation: dict[str, Any], settings: dict[str, Any]) -> tuple[str, str, str] | None:
    role = message["role"]
    with st.chat_message(role, avatar="🎓" if role == "assistant" else "👤"):
        if role == "user":
            st.markdown(message.get("content", ""))
            return None
        result = message.get("result")
        if not result:
            st.caption("Answer pending.")
            return None
        answer = result.get("answer")
        if answer:
            st.markdown(answer)
        elif result.get("status") == "no_evidence":
            st.info(result.get("error") or "The handbook did not contain enough evidence to answer this question.")
        elif result.get("error"):
            st.error(_friendly_error(result))
        if result.get("citation_warnings"):
            for warning in result["citation_warnings"]:
                st.warning(warning)
        render_sources(result, technical_details=bool(settings.get("show_metrics")))
        if settings.get("show_context") and result.get("retrieved_passages"):
            _render_uncited_context(result)
        if result.get("fallback_label") and result.get("fallback_passages"):
            st.warning(result["fallback_label"])
            with st.expander("Retrieved passages (not an AI-generated answer)"):
                for passage in result["fallback_passages"]:
                    st.markdown(
                        f"**{passage.get('filename') or 'Unknown source'} · PDF page "
                        f"{passage.get('pdf_page_number', passage.get('page_number', 'unavailable'))}**"
                    )
                    st.write(passage.get("text", ""))
        if settings.get("show_metrics"):
            render_metrics(result)
        answer_text = answer or result.get("fallback_label") or result.get("error") or "No answer available."
        st.download_button(
            "Download this answer",
            data=answer_text,
            file_name="ruhenga-answer.md",
            mime="text/markdown",
            key=f"download-answer-{message['id']}",
        )
        _render_feedback(message)
        if result.get("status") in {"generation_error", "retrieval_error", "context_budget_exceeded"}:
            if st.button("Retry", key=f"retry-{message['id']}"):
                return "retry", message["request_id"], message["id"]
        elif result.get("answer"):
            if st.button("Regenerate answer", key=f"regenerate-{message['id']}"):
                return "regenerate", message["request_id"], message["id"]
    return None


def _render_feedback(message: dict[str, Any]) -> None:
    with st.expander("Was this answer helpful?", expanded=bool(message.get("feedback"))):
        rating = st.feedback("thumbs", key=f"feedback-rating-{message['id']}")
        comment = st.text_input("Optional comment", key=f"feedback-comment-{message['id']}")
        if st.button("Save feedback", key=f"save-feedback-{message['id']}", disabled=rating is None):
            record_feedback(message, rating, comment)
            st.success("Feedback saved in this browser session only.")


def _render_uncited_context(result: dict[str, Any]) -> None:
    cited_chunks = {item.get("chunk_id") for item in result.get("cited_sources", [])}
    uncited = [item for item in result.get("retrieved_passages", []) if item.get("chunk_id") not in cited_chunks]
    if uncited:
        with st.expander("Retrieved context not cited in the answer"):
            st.caption("Retrieved passages are context, not verified support for the answer.")
            for passage in uncited:
                st.markdown(f"**{passage.get('filename') or 'Unknown source'} · PDF page {passage.get('pdf_page_number', 'unavailable')}**")
                st.write(passage.get("text", ""))


def _process_new_question(backend: Any, conversation: dict[str, Any], question: str, settings: dict[str, Any]) -> None:
    request_id, assistant_id = add_question(conversation, question)
    _run_request(backend, conversation, question.strip(), request_id, assistant_id, settings)


def _run_request(
    backend: Any,
    conversation: dict[str, Any],
    question: str,
    request_id: str,
    assistant_id: str,
    settings: dict[str, Any],
) -> None:
    st.session_state["ruhenga_processing_request"] = request_id
    with st.spinner("Searching the handbook and preparing a cited answer…"):
        result = backend.ask(question, dict(settings))
    assistant = next((item for item in conversation["messages"] if item["id"] == assistant_id), None)
    if assistant is not None:
        assistant["result"] = result
        assistant["content"] = result.get("answer") or ""
        conversation["updated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    st.session_state["ruhenga_processing_request"] = None


def _status_line(label: str, available: bool) -> None:
    icon = "🟢" if available else "🔴"
    st.markdown(f"<div class='ruhenga-status'>{icon} {label}: {'Ready' if available else 'Unavailable'}</div>", unsafe_allow_html=True)


def _friendly_error(result: dict[str, Any]) -> str:
    status = result.get("status")
    error = result.get("error") or "The request could not be completed."
    if status == "invalid_question":
        return error
    if status == "generation_error":
        return f"Local answer generation failed: {error}"
    if status == "retrieval_error":
        return f"Handbook retrieval failed: {error}"
    return str(error)


def _unavailable_status(model: str) -> dict[str, Any]:
    return {
        "ollama": {"available": False, "models": [], "error": "Local status check failed."},
        "selected_model": model,
        "selected_model_installed": False,
        "embedding_model": DEFAULT_MODEL_NAME,
        "embedding_available": False,
        "collection_name": "university_handbook",
        "database": {
            "available": False,
            "collection_available": False,
            "count": None,
            "filename": None,
            "error": "Local handbook status check failed.",
        },
    }


def _slug(value: str) -> str:
    cleaned = "".join(character.lower() if character.isalnum() else "-" for character in value)
    return "-".join(part for part in cleaned.split("-") if part)[:48] or "conversation"
