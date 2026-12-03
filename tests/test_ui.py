"""Streamlit UI tests using AppTest and a fully mocked RAG backend."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

import src.ui.app as ui_app
from src.ui.state import (
    add_question,
    add_response,
    clear_conversations,
    create_conversation,
    delete_conversation,
    export_json,
    export_markdown,
    find_turn,
    initialize_state,
    record_feedback,
    rename_conversation,
    replace_answer,
)


ROOT = Path(__file__).resolve().parents[1]


def _result(
    answer: str = "GPA is calculated using module grade points [S1].",
    *,
    status: str = "success",
) -> dict[str, Any]:
    source = {
        "source_id": "S1",
        "filename": "Student Handbook 2023/2024.pdf",
        "pdf_page_number": 87,
        "printed_page_number": 79,
        "chunk_id": "chunk-a",
        "cosine_similarity": 0.82,
        "text": "A handbook passage that supports the answer.",
    }
    uncited = {
        **source,
        "source_id": "S2",
        "chunk_id": "chunk-b",
        "text": "A retrieved passage not cited in the answer.",
    }
    return {
        "question": "How is GPA calculated?",
        "answer": answer,
        "status": status,
        "error": None,
        "cited_sources": [source] if answer else [],
        "retrieved_passages": [source, uncited],
        "context_passages": [source],
        "fallback_label": None,
        "fallback_passages": [],
        "num_retrieved_chunks": 2,
        "num_context_chunks": 1,
        "num_cited_sources": 1 if answer else 0,
        "model_name": "llama3.2:3b",
        "prompt_tokens": 42,
        "prompt_tokens_estimated": False,
        "output_tokens": 12,
        "times": {
            "query_embedding_seconds": 0.02,
            "database_retrieval_seconds": 0.01,
            "llm_generation_seconds": 1.2,
            "total_response_seconds": 1.4,
        },
    }


class FakeBackend:
    def __init__(self, results: list[dict[str, Any]] | None = None) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.results = list(results or [_result()])
        self.status_calls = 0

    def status(self, selected_model: str) -> dict[str, Any]:
        self.status_calls += 1
        return {
            "ollama": {"available": True, "models": ["llama3.2:3b"], "error": None},
            "selected_model": selected_model,
            "selected_model_installed": selected_model == "llama3.2:3b",
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
            "embedding_available": True,
            "collection_name": "university_handbook",
            "database": {
                "available": True,
                "collection_available": True,
                "count": 369,
                "filename": "Student Handbook 2023/2024.pdf",
                "error": None,
            },
        }

    def ask(self, question: str, settings: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((question, settings))
        if len(self.results) > 1:
            return self.results.pop(0)
        return self.results[0]


def _run_app(monkeypatch: pytest.MonkeyPatch, backend: FakeBackend) -> AppTest:
    monkeypatch.setattr(ui_app, "get_backend", lambda: backend)
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()


def _button(at: AppTest, label: str):
    return next(button for button in at.button if button.label == label)


def test_app_starts_with_branding_welcome_and_suggestions(monkeypatch: pytest.MonkeyPatch) -> None:
    at = _run_app(monkeypatch, FakeBackend())

    assert not at.exception
    assert any(element.value == "RuhEng AI" for element in at.title)
    captions = "\n".join(element.value for element in at.caption)
    assert "Your handbook. Your questions. Intelligent answers." in captions
    markdown = "\n".join(element.value for element in at.markdown)
    assert "What would you like to know?" in markdown
    assert any(button.label == "How is GPA calculated?" for button in at.button)
    assert len(at.chat_input) == 1


def test_suggestion_uses_backend_once_and_renders_validated_citation(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeBackend()
    at = _run_app(monkeypatch, backend)
    _button(at, "How is GPA calculated?").click().run()

    assert len(backend.calls) == 1
    assert backend.calls[0][0] == "How is GPA calculated?"
    assert any("GPA is calculated" in item.value for item in at.markdown)
    assert any("Handbook Sources" in item.label for item in at.expander)
    assert at.session_state["ruhenga_conversations"][0]["messages"][1]["result"]["cited_sources"][0]["source_id"] == "S1"


def test_typed_question_and_settings_rerun_do_not_duplicate_generation(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeBackend()
    at = _run_app(monkeypatch, backend)
    at.chat_input[0].set_value("How is GPA calculated?").run()
    assert len(backend.calls) == 1

    top_k = next(slider for slider in at.slider if slider.label == "Retrieved passages (Top-K)")
    top_k.set_value(7).run()
    assert len(backend.calls) == 1
    assert at.session_state["ruhenga_settings"]["top_k"] == 7


def test_new_chat_isolated_from_previous_conversation(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeBackend()
    at = _run_app(monkeypatch, backend)
    at.chat_input[0].set_value("How is GPA calculated?").run()
    old_conversation_id = at.session_state["ruhenga_active_conversation"]
    _button(at, "＋  New chat").click().run()

    conversations = at.session_state["ruhenga_conversations"]
    active_id = at.session_state["ruhenga_active_conversation"]
    assert active_id != old_conversation_id
    assert next(item for item in conversations if item["id"] == old_conversation_id)["messages"]
    assert next(item for item in conversations if item["id"] == active_id)["messages"] == []


def test_sidebar_can_select_rename_and_delete_a_conversation(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeBackend()
    at = _run_app(monkeypatch, backend)
    at.chat_input[0].set_value("How is GPA calculated?").run()
    previous_id = at.session_state["ruhenga_active_conversation"]
    _button(at, "＋  New chat").click().run()

    at.selectbox[0].set_value(previous_id).run()
    assert at.session_state["ruhenga_active_conversation"] == previous_id
    title = next(item for item in at.text_input if item.label == "Conversation title")
    title.set_value("GPA details")
    _button(at, "Rename").click().run()
    assert next(item for item in at.session_state["ruhenga_conversations"] if item["id"] == previous_id)["title"] == "GPA details"

    confirm = next(item for item in at.checkbox if item.label == "Confirm delete")
    confirm.check().run()
    _button(at, "Delete selected conversation").click().run()
    assert previous_id not in {item["id"] for item in at.session_state["ruhenga_conversations"]}


def test_no_evidence_and_invalid_question_are_rendered_without_fake_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    no_evidence = _result(
        "I could not verify the requested information in the supplied handbook context.",
        status="no_evidence",
    )
    no_evidence["cited_sources"] = []
    no_evidence["retrieved_passages"] = []
    invalid = _result(answer="", status="invalid_question")
    invalid["error"] = "Please enter a meaningful question."
    backend = FakeBackend([no_evidence, invalid])
    at = _run_app(monkeypatch, backend)
    at.chat_input[0].set_value("What is the stock price?").run()
    assert any("could not verify" in item.value for item in at.markdown)
    assert not any("Handbook Sources" in item.label for item in at.expander)

    at.chat_input[0].set_value("asdf").run()
    assert any("meaningful question" in item.value for item in at.error)


def test_retry_reuses_user_turn_and_regenerate_preserves_prior_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    failed = _result(answer="", status="generation_error")
    failed["error"] = "Ollama is not running."
    successful = _result("A new validated answer [S1].")
    backend = FakeBackend([failed, successful, successful])
    at = _run_app(monkeypatch, backend)
    at.chat_input[0].set_value("How is GPA calculated?").run()
    _button(at, "Retry").click().run()

    messages = at.session_state["ruhenga_conversations"][0]["messages"]
    assert sum(item["role"] == "user" for item in messages) == 1
    assert len(backend.calls) == 2
    assert messages[1]["result"]["answer"] == successful["answer"]

    _button(at, "Regenerate answer").click().run()
    messages = at.session_state["ruhenga_conversations"][0]["messages"]
    answers = [item["result"]["answer"] for item in messages if item["role"] == "assistant"]
    assert sum(item["role"] == "user" for item in messages) == 1
    assert answers == [successful["answer"], successful["answer"]]
    assert len(backend.calls) == 3


def test_failed_model_status_and_search_only_fallback_are_labeled(monkeypatch: pytest.MonkeyPatch) -> None:
    fallback = _result(answer="", status="generation_error")
    fallback["error"] = "Ollama is unavailable."
    fallback["fallback_label"] = "Search-only fallback: these are retrieved passages, not a generated answer."
    fallback["fallback_passages"] = [
        {"filename": "Student Handbook.pdf", "pdf_page_number": 8, "text": "Retrieved-only text."}
    ]
    backend = FakeBackend([fallback])
    at = _run_app(monkeypatch, backend)
    at.chat_input[0].set_value("How is GPA calculated?").run()

    assert any("Ollama is unavailable" in item.value for item in at.error)
    assert any("not a generated answer" in item.value for item in at.warning)
    assert at.session_state["ruhenga_conversations"][0]["messages"][1]["result"]["fallback_passages"]


def test_settings_persist_and_uncited_context_is_separate(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeBackend()
    at = _run_app(monkeypatch, backend)
    at.chat_input[0].set_value("How is GPA calculated?").run()
    context_toggle = next(item for item in at.checkbox if item.label == "Show retrieved context")
    context_toggle.check().run()

    assert at.session_state["ruhenga_settings"]["show_context"] is True
    assert any("Retrieved context not cited in the answer" in item.label for item in at.expander)


def test_feedback_and_exports_preserve_answer_sources_and_metrics() -> None:
    state: dict[str, Any] = {}
    initialize_state(state)
    conversation = state["ruhenga_conversations"][0]
    request_id, assistant_id = add_question(conversation, "What is GPA?")
    result = _result()
    assert replace_answer(conversation, request_id, result)
    assistant = next(item for item in conversation["messages"] if item["id"] == assistant_id)
    record_feedback(assistant, 1, "Helpful")

    markdown = export_markdown(conversation)
    payload = export_json(conversation)
    assert "GPA is calculated" in markdown
    assert "PDF page 87" in markdown
    assert '"cosine_similarity": 0.82' in payload
    assert '"comment": "Helpful"' in payload


def test_session_state_conversations_can_rename_select_delete_and_clear() -> None:
    first: dict[str, Any] = {}
    second: dict[str, Any] = {}
    initialize_state(first)
    initialize_state(second)
    original = first["ruhenga_conversations"][0]
    request_id, _ = add_question(original, "How is GPA calculated?")
    regenerate_id = add_response(original, request_id)
    assert find_turn(original, request_id)[1] == regenerate_id
    assert rename_conversation(original, "Academic questions")

    extra = create_conversation(first)
    assert first["ruhenga_active_conversation"] == extra["id"]
    delete_conversation(first, extra["id"])
    assert first["ruhenga_active_conversation"] == original["id"]
    assert second["ruhenga_conversations"][0]["messages"] == []
    clear_conversations(first)
    assert len(first["ruhenga_conversations"]) == 1
    assert first["ruhenga_conversations"][0]["messages"] == []
