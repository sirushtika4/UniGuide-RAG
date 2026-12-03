"""Session-local conversation state and export helpers."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any, MutableMapping

from src.generation import DEFAULT_GENERATION_MODEL, GenerationConfig
from src.rag_pipeline import (
    DEFAULT_MIN_SIMILARITY,
    PipelineConfig,
)

def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def initialize_state(state: MutableMapping[str, Any]) -> None:
    """Initialize per-browser-session chat state without replacing existing history."""
    state.setdefault("ruhenga_conversations", [])
    state.setdefault("ruhenga_active_conversation", None)
    generation_config = GenerationConfig.from_env()
    pipeline_config = PipelineConfig.from_env(generation_config)
    state.setdefault(
        "ruhenga_settings",
        {
            "model": generation_config.model or DEFAULT_GENERATION_MODEL,
            "top_k": pipeline_config.top_k,
            "use_min_similarity": pipeline_config.min_similarity is not None,
            "min_similarity": (
                pipeline_config.min_similarity
                if pipeline_config.min_similarity is not None
                else DEFAULT_MIN_SIMILARITY
            ),
            "exclude_toc": pipeline_config.exclude_table_of_contents,
            "temperature": generation_config.temperature,
            "show_context": False,
            "show_metrics": False,
        },
    )
    state.setdefault("ruhenga_processing_request", None)
    if not state["ruhenga_conversations"]:
        create_conversation(state)
    elif state["ruhenga_active_conversation"] not in {
        item["id"] for item in state["ruhenga_conversations"]
    }:
        state["ruhenga_active_conversation"] = state["ruhenga_conversations"][0]["id"]


def create_conversation(state: MutableMapping[str, Any]) -> dict[str, Any]:
    conversation = {
        "id": uuid.uuid4().hex,
        "title": "New chat",
        "created_at": _now(),
        "updated_at": _now(),
        "messages": [],
    }
    state["ruhenga_conversations"].insert(0, conversation)
    state["ruhenga_active_conversation"] = conversation["id"]
    return conversation


def get_active_conversation(state: MutableMapping[str, Any]) -> dict[str, Any]:
    active_id = state.get("ruhenga_active_conversation")
    for conversation in state.get("ruhenga_conversations", []):
        if conversation["id"] == active_id:
            return conversation
    return create_conversation(state)


def add_question(conversation: dict[str, Any], question: str) -> tuple[str, str]:
    """Append one user turn and one linked pending answer; return their IDs."""
    cleaned = question.strip()
    request_id = uuid.uuid4().hex
    user_id = uuid.uuid4().hex
    assistant_id = uuid.uuid4().hex
    conversation["messages"].append(
        {"id": user_id, "role": "user", "content": cleaned, "request_id": request_id}
    )
    conversation["messages"].append(
        {
            "id": assistant_id,
            "role": "assistant",
            "content": "",
            "request_id": request_id,
            "result": None,
            "feedback": None,
        }
    )
    if conversation["title"] == "New chat":
        conversation["title"] = cleaned[:48] + ("…" if len(cleaned) > 48 else "")
    conversation["updated_at"] = _now()
    return request_id, assistant_id


def replace_answer(conversation: dict[str, Any], request_id: str, result: dict[str, Any]) -> bool:
    """Replace the answer payload for a request, supporting retry without duplicate turns."""
    for message in conversation["messages"]:
        if message.get("role") == "assistant" and message.get("request_id") == request_id:
            message["result"] = result
            message["content"] = result.get("answer") or ""
            conversation["updated_at"] = _now()
            return True
    return False


def add_response(conversation: dict[str, Any], request_id: str) -> str:
    """Append a new answer attempt for regeneration while retaining prior answers."""
    assistant_id = uuid.uuid4().hex
    conversation["messages"].append(
        {
            "id": assistant_id,
            "role": "assistant",
            "content": "",
            "request_id": request_id,
            "result": None,
            "feedback": None,
        }
    )
    conversation["updated_at"] = _now()
    return assistant_id


def find_turn(conversation: dict[str, Any], request_id: str) -> tuple[str, str] | None:
    for index, message in enumerate(conversation["messages"]):
        if message.get("role") == "user" and message.get("request_id") == request_id:
            question = message.get("content", "")
            assistant = next(
                (
                    item
                    for item in reversed(conversation["messages"][index + 1 :])
                    if item.get("role") == "assistant" and item.get("request_id") == request_id
                ),
                None,
            )
            if assistant is not None:
                return question, assistant["id"]
    return None


def rename_conversation(conversation: dict[str, Any], title: str) -> bool:
    cleaned = title.strip()
    if not cleaned:
        return False
    conversation["title"] = cleaned[:80]
    conversation["updated_at"] = _now()
    return True


def record_feedback(message: dict[str, Any], rating: int, comment: str = "") -> None:
    message["feedback"] = {
        "rating": "down" if rating == 0 else "up",
        "comment": comment.strip() or None,
        "saved_at": _now(),
    }


def delete_conversation(state: MutableMapping[str, Any], conversation_id: str) -> None:
    state["ruhenga_conversations"] = [
        item for item in state["ruhenga_conversations"] if item["id"] != conversation_id
    ]
    if state.get("ruhenga_active_conversation") == conversation_id:
        state["ruhenga_active_conversation"] = None
    if not state["ruhenga_conversations"]:
        create_conversation(state)
    elif state["ruhenga_active_conversation"] is None:
        state["ruhenga_active_conversation"] = state["ruhenga_conversations"][0]["id"]


def clear_conversations(state: MutableMapping[str, Any]) -> None:
    state["ruhenga_conversations"] = []
    state["ruhenga_active_conversation"] = None
    create_conversation(state)


def export_json(conversation: dict[str, Any]) -> str:
    return json.dumps(conversation, ensure_ascii=False, indent=2, default=str)


def export_markdown(conversation: dict[str, Any]) -> str:
    lines = [f"# {conversation['title']}", "", "Exported from RuhEng AI.", ""]
    for message in conversation["messages"]:
        if message["role"] == "user":
            lines.extend((f"## You", "", str(message["content"]), ""))
            continue
        result = message.get("result") or {}
        lines.extend(("## RuhEng AI", ""))
        if result.get("answer"):
            lines.extend((str(result["answer"]), ""))
        elif result.get("fallback_label"):
            lines.extend((f"_{result['fallback_label']}_", ""))
        if result.get("cited_sources"):
            lines.extend(("### Handbook Sources", ""))
            for source in result["cited_sources"]:
                pdf_page = source.get("pdf_page_number", source.get("page_number"))
                printed_page = source.get("printed_page_number")
                location = f"PDF page {pdf_page}" if pdf_page is not None else "PDF page unavailable"
                if printed_page is not None:
                    location += f"; printed handbook page {printed_page}"
                lines.append(f"- [{source.get('source_id', 'Source')}] {source.get('filename', 'Unknown source')}, {location}")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"
