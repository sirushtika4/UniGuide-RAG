"""Composable retrieval-augmented answer workflow for the handbook assistant."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
import os
import math
from typing import Any, Mapping, Sequence

from src.generation import (
    DEFAULT_CONTEXT_WINDOW,
    DEFAULT_MAX_OUTPUT_TOKENS,
    GenerationConfig,
    GenerationError,
    GenerationResult,
    OllamaGenerator,
)
from src.prompts import build_messages
from src.retrieval import (
    DEFAULT_TOP_K,
    HandbookRetriever,
    InvalidQuestionError,
    RetrievalError,
)


DEFAULT_MIN_SIMILARITY = 0.35
DEFAULT_EXCLUDE_TABLE_OF_CONTENTS = True
_CITATION_RE = re.compile(r"\[S([^\]]*)\]", re.IGNORECASE)
_ACADEMIC_TERMS = {
    "academic", "attendance", "course", "degree", "exam", "examination", "faculty",
    "gpa", "cgpa", "grade", "graduation", "handbook", "module", "student", "university",
}


@dataclass(frozen=True)
class PipelineConfig:
    """Retrieval and prompt budget settings, overridable by CLI/environment."""

    top_k: int = DEFAULT_TOP_K
    min_similarity: float | None = DEFAULT_MIN_SIMILARITY
    exclude_table_of_contents: bool = DEFAULT_EXCLUDE_TABLE_OF_CONTENTS
    context_window: int = DEFAULT_CONTEXT_WINDOW
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS

    def __post_init__(self) -> None:
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int) or self.top_k <= 0:
            raise ValueError("top_k must be a positive integer.")
        if self.context_window <= 0 or self.max_output_tokens <= 0:
            raise ValueError("context_window and max_output_tokens must be positive integers.")
        if self.max_output_tokens >= self.context_window:
            raise ValueError("max_output_tokens must be smaller than context_window.")
        if self.min_similarity is not None and (
            isinstance(self.min_similarity, bool)
            or not isinstance(self.min_similarity, (int, float))
            or not math.isfinite(self.min_similarity)
            or not -1 <= self.min_similarity <= 1
        ):
            raise ValueError("min_similarity must be a finite number between -1 and 1.")

    @classmethod
    def from_env(cls, generation_config: GenerationConfig | None = None) -> "PipelineConfig":
        """Load evaluated retrieval defaults and user overrides from environment."""
        threshold_text = os.getenv("UNIGUIDE_MIN_SIMILARITY", str(DEFAULT_MIN_SIMILARITY)).strip()
        threshold = None if threshold_text.casefold() in {"", "none", "off", "disabled"} else float(threshold_text)
        exclude_text = os.getenv("UNIGUIDE_EXCLUDE_TOC", "true").strip().casefold()
        exclude_contents = exclude_text in {"1", "true", "yes", "on"}
        return cls(
            top_k=int(os.getenv("UNIGUIDE_TOP_K", str(DEFAULT_TOP_K))),
            min_similarity=threshold,
            exclude_table_of_contents=exclude_contents,
            context_window=(generation_config.context_window if generation_config else DEFAULT_CONTEXT_WINDOW),
            max_output_tokens=(
                generation_config.max_output_tokens if generation_config else DEFAULT_MAX_OUTPUT_TOKENS
            ),
        )


def _source_text(result: Mapping[str, Any]) -> str:
    return " ".join(str(result.get("text", "")).casefold().split())


def _deduplicate_passages(results: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Drop exact/contained same-page duplicates while retaining partial overlaps."""
    unique: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for raw in results:
        item = dict(raw)
        chunk_id = str(item.get("chunk_id") or "")
        text = _source_text(item)
        if (chunk_id and chunk_id in seen_ids) or not text:
            continue
        filename = item.get("filename")
        page = item.get("pdf_page_number", item.get("page_number"))
        duplicate_index: int | None = None
        for index, existing in enumerate(unique):
            if (
                existing.get("filename") != filename
                or existing.get("pdf_page_number", existing.get("page_number")) != page
            ):
                continue
            existing_text = _source_text(existing)
            if text in existing_text:
                duplicate_index = -1
                break
            if existing_text in text:
                duplicate_index = index
                break
        if duplicate_index == -1:
            continue
        if duplicate_index is not None:
            prior_id = str(unique[duplicate_index].get("chunk_id") or "")
            if prior_id:
                seen_ids.discard(prior_id)
            unique.pop(duplicate_index)
        unique.append(item)
        if chunk_id:
            seen_ids.add(chunk_id)
    return unique


def _source_reference(index: int, item: Mapping[str, Any]) -> dict[str, Any]:
    source = dict(item)
    source["source_id"] = f"S{index}"
    return source


def _message_byte_upper_bound(messages: Sequence[Mapping[str, str]]) -> int:
    """Conservative preflight budget when no Ollama tokenizer endpoint is exposed."""
    # UTF-8 bytes upper-bound ordinary tokenizer pieces; reserve chat-template overhead.
    return sum(len(message["content"].encode("utf-8")) for message in messages) + 32 * len(messages)


def _count_prompt_tokens(generator: Any, messages: Sequence[Mapping[str, str]]) -> tuple[int, bool]:
    counter = getattr(generator, "count_tokens", None)
    if callable(counter):
        value = counter(messages)
        if isinstance(value, int) and value >= 0:
            return value, False
    return _message_byte_upper_bound(messages), True


def _validate_citations(answer: str, sources: Sequence[Mapping[str, Any]]) -> tuple[str, list[str], list[str]]:
    allowed = {str(source["source_id"]): source for source in sources}
    cited: list[str] = []
    invalid: list[str] = []

    def replace(match: re.Match[str]) -> str:
        digits = match.group(1)
        citation = f"S{digits}"
        if digits.isdigit() and citation in allowed:
            if citation not in cited:
                cited.append(citation)
            return f"[{citation}]"
        if citation not in invalid:
            invalid.append(citation)
        return "[unverified citation removed]"

    return _CITATION_RE.sub(replace, answer), cited, invalid


class RAGPipeline:
    """Reusable, stateless-per-question retrieval and generation service."""

    def __init__(
        self,
        retriever: Any | None = None,
        generator: Any | None = None,
        *,
        config: PipelineConfig | None = None,
        generation_config: GenerationConfig | None = None,
        search_only_fallback: bool = True,
    ) -> None:
        selected_generation_config = generation_config or GenerationConfig.from_env()
        self.config = config or PipelineConfig.from_env(selected_generation_config)
        self.retriever = retriever if retriever is not None else HandbookRetriever()
        self.generator = (
            generator
            if generator is not None
            else OllamaGenerator(
                selected_generation_config
                if generation_config is not None or config is None
                else GenerationConfig(
                    host=selected_generation_config.host,
                    model=selected_generation_config.model,
                    temperature=selected_generation_config.temperature,
                    context_window=self.config.context_window,
                    max_output_tokens=self.config.max_output_tokens,
                    timeout_seconds=selected_generation_config.timeout_seconds,
                )
            )
        )
        self.search_only_fallback = search_only_fallback

    @property
    def model_name(self) -> str:
        return str(getattr(self.generator, "model_name", "unknown"))

    def check_ready(self) -> dict[str, Any]:
        """Check the local model server and selected model before a chat session."""
        check = getattr(self.generator, "check_available", None)
        if not callable(check):
            return {"available": True, "model_name": self.model_name}
        return check()

    def ask(self, question: str) -> dict[str, Any]:
        """Retrieve evidence, fit complete passages, generate and validate citations."""
        started = time.perf_counter()
        try:
            retrieval = self.retriever.search(
                question,
                top_k=self.config.top_k,
                min_similarity=self.config.min_similarity,
                exclude_table_of_contents=self.config.exclude_table_of_contents,
            )
        except InvalidQuestionError as exc:
            return self._empty_result(question, "invalid_question", str(exc), started)
        except (RetrievalError, ValueError) as exc:
            return self._empty_result(question, "retrieval_error", str(exc), started)
        except Exception as exc:
            return self._empty_result(question, "retrieval_error", f"Retrieval failed: {exc}", started)

        retrieved = _deduplicate_passages(retrieval.get("results", []))
        common = {
            "question": question,
            "answer": None,
            "cited_sources": [],
            "retrieved_passages": retrieved,
            "context_passages": [],
            "model_name": self.model_name,
            "status": "pending",
            "error": None,
            "citation_ids_valid": True,
            "citation_coverage": False,
            "citation_support": "not_automatically_verified",
            "citation_warnings": [],
            "fallback_label": None,
            "fallback_passages": [],
            "num_retrieved_chunks": len(retrieval.get("results", [])),
            "num_context_chunks": 0,
            "num_cited_sources": 0,
            "prompt_tokens": None,
            "prompt_tokens_estimated": False,
            "output_tokens": None,
            "model_load_time_seconds": None,
            "times": {
                "embedding_model_initialization_seconds": retrieval.get(
                    "model_initialization_time_seconds", 0.0
                ),
                "query_embedding_seconds": retrieval.get("embedding_time_seconds", 0.0),
                "database_retrieval_seconds": retrieval.get("retrieval_time_seconds", 0.0),
                "prompt_construction_seconds": 0.0,
                "prompt_token_counting_seconds": 0.0,
                "llm_generation_seconds": 0.0,
                "total_response_seconds": 0.0,
            },
        }
        if not retrieved:
            answer = "I could not verify the requested information in the supplied handbook context."
            if _ACADEMIC_TERMS.intersection(re.findall(r"[a-z]+", question.casefold())):
                answer += " For an important academic decision, please confirm with the relevant university office."
            common.update(
                status="no_evidence",
                answer=answer,
            )
            common["times"]["total_response_seconds"] = time.perf_counter() - started
            return common

        prompt_started = time.perf_counter()
        budget = self.config.context_window - self.config.max_output_tokens
        selected: list[dict[str, Any]] = []
        messages: list[dict[str, str]] | None = None
        prompt_budget_count: int | None = None
        prompt_is_estimate = False
        token_counting_seconds = 0.0
        try:
            candidate = list(retrieved)
            while candidate:
                sources = [_source_reference(index, source) for index, source in enumerate(candidate, 1)]
                candidate_messages = build_messages(question, sources)
                token_started = time.perf_counter()
                count, estimated = _count_prompt_tokens(self.generator, candidate_messages)
                token_counting_seconds += time.perf_counter() - token_started
                if count <= budget:
                    selected = candidate
                    messages = candidate_messages
                    prompt_budget_count = count
                    prompt_is_estimate = estimated
                    break
                # Keep the higher-ranked complete passages and retry without the last one.
                candidate.pop()
        except GenerationError as exc:
            elapsed_prompt = time.perf_counter() - prompt_started
            common["times"]["prompt_token_counting_seconds"] = token_counting_seconds
            common["times"]["prompt_construction_seconds"] = max(
                0.0, elapsed_prompt - token_counting_seconds
            )
            common.update(
                status="generation_error",
                error=str(exc),
                fallback_label=(
                    "Search-only fallback: these are retrieved handbook passages, not a generated answer."
                    if self.search_only_fallback
                    else None
                ),
                fallback_passages=retrieved if self.search_only_fallback else [],
            )
            common["times"]["total_response_seconds"] = time.perf_counter() - started
            return common
        elapsed_prompt = time.perf_counter() - prompt_started
        common["times"]["prompt_token_counting_seconds"] = token_counting_seconds
        common["times"]["prompt_construction_seconds"] = max(0.0, elapsed_prompt - token_counting_seconds)
        if not selected or messages is None:
            common.update(
                status="context_budget_exceeded",
                error="No complete retrieved passage fits the configured prompt budget.",
            )
            common["times"]["total_response_seconds"] = time.perf_counter() - started
            return common
        sources = [_source_reference(index, source) for index, source in enumerate(selected, 1)]
        common["retrieved_passages"] = retrieved
        common["context_passages"] = sources
        common["num_context_chunks"] = len(selected)
        common["prompt_tokens"] = prompt_budget_count
        common["prompt_tokens_estimated"] = prompt_is_estimate

        generation_started = time.perf_counter()
        try:
            generated = self.generator.generate(messages)
        except GenerationError as exc:
            common.update(
                status="generation_error",
                error=str(exc),
                fallback_label=(
                    "Search-only fallback: these are retrieved handbook passages, not a generated answer."
                    if self.search_only_fallback
                    else None
                ),
                fallback_passages=selected if self.search_only_fallback else [],
            )
            common["times"]["llm_generation_seconds"] = time.perf_counter() - generation_started
            common["times"]["total_response_seconds"] = time.perf_counter() - started
            return common
        except Exception as exc:
            common.update(
                status="generation_error",
                error=f"Generation failed: {exc}",
                fallback_label=(
                    "Search-only fallback: these are retrieved handbook passages, not a generated answer."
                    if self.search_only_fallback
                    else None
                ),
                fallback_passages=selected if self.search_only_fallback else [],
            )
            common["times"]["llm_generation_seconds"] = time.perf_counter() - generation_started
            common["times"]["total_response_seconds"] = time.perf_counter() - started
            return common

        generation_time = time.perf_counter() - generation_started
        answer = generated.answer if isinstance(generated, GenerationResult) else getattr(generated, "answer", None)
        if not isinstance(answer, str) or not answer.strip():
            common.update(
                status="generation_error",
                error="Generation returned an empty or malformed answer.",
                fallback_label=(
                    "Search-only fallback: these are retrieved handbook passages, not a generated answer."
                    if self.search_only_fallback
                    else None
                ),
                fallback_passages=selected if self.search_only_fallback else [],
            )
            common["times"]["llm_generation_seconds"] = generation_time
            common["times"]["total_response_seconds"] = time.perf_counter() - started
            return common

        cleaned_answer, citation_ids, invalid_ids = _validate_citations(answer.strip(), sources)
        source_by_id = {source["source_id"]: source for source in sources}
        cited_sources = [source_by_id[source_id] for source_id in citation_ids]
        warnings: list[str] = []
        if invalid_ids:
            warnings.append("Removed fabricated or unknown citation identifiers: " + ", ".join(invalid_ids))
        if not citation_ids:
            warnings.append("The generated response did not cite a retrieved source.")
        status = "success_with_citation_warnings" if warnings else "success"
        common.update(
            answer=cleaned_answer,
            cited_sources=cited_sources,
            status=status,
            citation_ids_valid=not invalid_ids,
            citation_coverage=bool(citation_ids),
            citation_warnings=warnings,
            num_cited_sources=len(cited_sources),
            output_tokens=getattr(generated, "output_tokens", None),
            prompt_tokens=(
                generated.prompt_tokens
                if getattr(generated, "prompt_tokens", None) is not None
                else prompt_budget_count
            ),
            prompt_tokens_estimated=(
                False if getattr(generated, "prompt_tokens", None) is not None else prompt_is_estimate
            ),
            model_load_time_seconds=getattr(generated, "model_load_time_seconds", None),
            model_name=getattr(generated, "model_name", self.model_name),
        )
        common["times"]["llm_generation_seconds"] = getattr(
            generated, "generation_time_seconds", generation_time
        )
        common["times"]["total_response_seconds"] = time.perf_counter() - started
        return common

    def _empty_result(self, question: str, status: str, error: str, started: float) -> dict[str, Any]:
        return {
            "question": question,
            "answer": None,
            "cited_sources": [],
            "retrieved_passages": [],
            "context_passages": [],
            "model_name": self.model_name,
            "status": status,
            "error": error,
            "citation_ids_valid": True,
            "citation_coverage": False,
            "citation_support": "not_automatically_verified",
            "citation_warnings": [],
            "fallback_label": None,
            "fallback_passages": [],
            "num_retrieved_chunks": 0,
            "num_context_chunks": 0,
            "num_cited_sources": 0,
            "prompt_tokens": None,
            "prompt_tokens_estimated": False,
            "output_tokens": None,
            "model_load_time_seconds": None,
            "times": {
                "embedding_model_initialization_seconds": 0.0,
                "query_embedding_seconds": 0.0,
                "database_retrieval_seconds": 0.0,
                "prompt_construction_seconds": 0.0,
                "prompt_token_counting_seconds": 0.0,
                "llm_generation_seconds": 0.0,
                "total_response_seconds": time.perf_counter() - started,
            },
        }
