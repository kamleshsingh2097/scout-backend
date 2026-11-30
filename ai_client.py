"""
Swappable LLM client behind BaseLLMClient.
- Phase 1: GeminiLLMClient (google-genai SDK, gemini-3.5-flash-lite)
- Phase 2: OpenAICompatLLMClient (openai SDK, openai/gpt-oss-120b)
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Callable

from google import genai
from google.genai import types

from chat_utils import build_retry_queries
from config import settings
from interfaces import BaseLLMClient, BaseRetriever
from logger_config import get_logger, log_token_usage
from models import ChatResponse, RetrievedSource, TokenUsage

logger = get_logger(__name__)

MAX_TOOL_ROUNDS = 4
REFUSAL_ANSWER = "I do not know based on the current portal's documentation."
EMPTY_ANSWER = "I could not generate an answer right now. Please try again."
UPSTREAM_ERROR_ANSWER = "The documentation assistant is temporarily unavailable. Please try again shortly."


def snippet_of(text: str, limit: int = 16) -> str:
    words = text.split()
    if len(words) <= limit:
        return " ".join(words)
    return " ".join(words[:limit]) + " ..."


def build_portal_instructions(portal_id: str) -> str:
    return f"""
You are the dedicated documentation assistant for the **{portal_id.upper()}** portal ONLY.

1. ROUTING:
- Respond to simple greetings and small talk directly without calling tools.
- If the user's question relies on prior chat history (e.g., "it", "they", "that screen"), first call `reformulate_question_from_history`, then call `search_knowledge_base`.
- If the question is already standalone, call `search_knowledge_base` directly.
- Preserve exact technical terms (API paths, button labels, field names, error codes) in your search query.

2. STRICT ISOLATION & GROUNDING RULES:
- Answer using ONLY the retrieved chunks from the {portal_id.upper()} portal.
- NEVER guess, fabricate URLs, or reference features from other portals.
- For how-to questions, give a clear numbered list using exact button and field names from the chunks.
- If context is missing, insufficient, or no chunks match, reply EXACTLY: "{REFUSAL_ANSWER}"

3. OUTPUT:
- Reply with clean Markdown text only. Do not output JSON.
- Do not write a manual list of sources; the server attaches clickable citations automatically.
- Use text only. Never include images, screenshots, image links or Markdown image syntax in the answer; describe steps in words using the exact labels from the chunks.
""".strip()


SUMMARY_INSTRUCTION = (
    "You maintain a running summary of a conversation. Given the existing summary and the new messages "
    "below, produce an updated summary of at most {max_words} words. Keep: user goals, decisions made, "
    "preferences, unresolved questions, and key facts. Preserve exact values (names, IDs, dates, amounts, "
    "codes) word for word. Drop greetings and small talk. Output only the summary."
)


def build_prompt(
    question: str,
    history: list[dict[str, str]],
    chat_summary: str = "",
    state_text: str = "",
) -> str:
    if not history:
        history_text = "No prior conversation history."
    else:
        lines = [
            f"{'User' if t.get('role') == 'user' else 'Assistant'}: {t.get('content', '').strip()}"
            for t in history
        ]
        history_text = "\n".join(lines)

    # Order matters: the stable parts (summary, exact values) come first so provider-side prefix
    # caching can reuse them; the fast-changing parts (recent history, new question) come last.
    summary_block = ""
    if chat_summary:
        summary_block = f"Summary of earlier conversation:\n```\n{chat_summary}\n```\n\n"
    state_block = ""
    if state_text:
        state_block = f"Exact values the user has given (use them verbatim):\n```\n{state_text}\n```\n\n"

    return (
        f"{summary_block}"
        f"{state_block}"
        f"Conversation History:\n```\n{history_text}\n```\n\n"
        f"Current Question:\n```\n{question}\n```\n\nAnswer:"
    )


class SearchTracker:
    def __init__(self) -> None:
        self.searches = 0
        self.attempts = 0  # highest attempt number used by any search call
        self.chunks: list[dict[str, Any]] = []


StatusCallback = Callable[[str], None]


def _emit(on_status: StatusCallback | None, message: str) -> None:
    if on_status is None:
        return
    try:
        on_status(message)
    except Exception:  # a broken status listener must never break answering
        logger.exception("Status callback failed")


def make_contextualize_tool(on_status: StatusCallback | None = None):
    def reformulate_question_from_history(standalone_question: str) -> str:
        """
        Rewrite an ambiguous follow-up question into a standalone search question
        using the conversation history.
        """
        logger.info("Reformulated question: %s", standalone_question)
        _emit(on_status, "Understanding your follow-up question...")
        return standalone_question

    return reformulate_question_from_history


def make_search_tool(
    retriever: BaseRetriever,
    tracker: SearchTracker,
    last_topic: str = "",
    on_status: StatusCallback | None = None,
):
    def search_knowledge_base(standalone_query: str):
        """
        Search this portal's documentation using hybrid FAISS + BM25 retrieval.
        Pass a complete, standalone query.
        """
        tracker.searches += 1
        queries = build_retry_queries(standalone_query, last_topic, settings.MAX_SEARCH_ATTEMPTS)
        relevant: list[dict[str, Any]] = []

        for attempt, query in enumerate(queries, start=1):
            tracker.attempts = max(tracker.attempts, attempt)
            if attempt == 1:
                _emit(on_status, "Searching documentation...")
            else:
                _emit(
                    on_status,
                    f"No strong match yet. Retrying with a reworded search (attempt {attempt} of {len(queries)})...",
                )
            retrieved = retriever.search(query, k=settings.TOP_K)
            relevant = retriever.filter_relevant(retrieved)
            logger.info(
                "Attempt %d/%d query=%r: retrieved %d chunks, %d passed relevance gate",
                attempt, len(queries), query, len(retrieved), len(relevant),
            )
            if relevant:
                break

        if not relevant:
            return {"answer": REFUSAL_ANSWER, "sources": []}

        seen_keys = {(c["document"], c["chunk_index"]) for c in tracker.chunks}
        for chunk in relevant:
            key = (chunk["document"], chunk["chunk_index"])
            if key not in seen_keys:
                tracker.chunks.append(chunk)
                seen_keys.add(key)

        return [
            {
                "title": chunk.get("title", chunk["document"]),
                "section": chunk.get("section", ""),
                "text": chunk["text"],
            }
            for chunk in relevant
        ]

    return search_knowledge_base


def build_sources(chunks: list[dict[str, Any]], static_root: Path | None) -> list[RetrievedSource]:
    return [
        RetrievedSource(
            document=chunk["document"],
            chunk_index=chunk["chunk_index"],
            portal=chunk.get("portal", ""),
            title=chunk.get("title", ""),
            section=chunk.get("section", ""),
            url=chunk.get("url", ""),
            snippet=snippet_of(chunk["text"]),
            distance=chunk.get("distance", 0.0),
            bm25_score=chunk.get("bm25_score", 0.0),
            rrf_score=chunk.get("rrf_score", 0.0),
            retrieved_by=chunk.get("retrieved_by", []),
        )
        for chunk in chunks
    ]


class GeminiLLMClient(BaseLLMClient):
    """Phase 1 LLM client powered by Google GenAI SDK."""

    def __init__(self) -> None:
        if not settings.GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is not set in .env.")
        self.model = settings.GEMINI_MODEL
        self.models = [self.model]
        if settings.FALLBACK_MODEL and settings.FALLBACK_MODEL != self.model:
            self.models.append(settings.FALLBACK_MODEL)
        self.max_output_tokens = settings.MAX_OUTPUT_TOKENS
        self.client = genai.Client(
            api_key=settings.GEMINI_API_KEY,
            http_options=types.HttpOptions(
                api_version="v1beta",
                timeout=int(settings.LLM_TIMEOUT_SECONDS * 1000),
            ),
        )

    async def count_tokens(self, text: str) -> int:
        """Exact token count from Gemini's own counting endpoint."""
        result = await self.client.aio.models.count_tokens(model=self.model, contents=text)
        return int(getattr(result, "total_tokens", 0) or 0)

    async def summarize(
        self, existing_summary: str, messages_text: str, max_words: int, portal_id: str = ""
    ) -> str:
        """Merge old messages into the rolling summary (also used with no messages to re-compress it)."""
        prompt = (
            f"Existing summary:\n{existing_summary or '(none)'}\n\n"
            f"New messages:\n{messages_text or '(none: only shorten the existing summary)'}"
        )
        config = types.GenerateContentConfig(
            system_instruction=SUMMARY_INSTRUCTION.format(max_words=max_words),
            max_output_tokens=max(self.max_output_tokens, 1024),
        )
        last_error: Exception | None = None
        for model in self.models:
            try:
                response = await self.client.aio.models.generate_content(
                    model=model, contents=prompt, config=config
                )
            except Exception as exc:
                logger.error("Summary model %s failed (%s): %s", model, type(exc).__name__, exc)
                last_error = exc
                continue

            meta = getattr(response, "usage_metadata", None)
            log_token_usage(
                logger=logger,
                portal_id=portal_id,
                provider="gemini",
                model=model,
                mode="summary",
                prompt_tokens=(getattr(meta, "prompt_token_count", 0) or 0) if meta else 0,
                completion_tokens=(getattr(meta, "candidates_token_count", 0) or 0) if meta else 0,
                total_tokens=(getattr(meta, "total_token_count", 0) or 0) if meta else 0,
            )
            text = (getattr(response, "text", "") or "").strip()
            if text:
                return text
        raise RuntimeError("All models failed while summarizing") from last_error

    def generate_json_sync(
        self, prompt: str, system_instruction: str, portal_id: str = ""
    ) -> tuple[str, str]:
        """Blocking one-shot call (used during sync) that asks for a JSON reply. Returns (text, model_used)."""
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            max_output_tokens=max(self.max_output_tokens, 1024),
        )
        last_error: Exception | None = None
        for model in self.models:
            try:
                response = self.client.models.generate_content(model=model, contents=prompt, config=config)
            except Exception as exc:
                logger.error("Suggestion model %s failed (%s): %s", model, type(exc).__name__, exc)
                last_error = exc
                continue

            meta = getattr(response, "usage_metadata", None)
            usage = TokenUsage(
                prompt_tokens=(getattr(meta, "prompt_token_count", 0) or 0) if meta else 0,
                completion_tokens=(getattr(meta, "candidates_token_count", 0) or 0) if meta else 0,
                total_tokens=(getattr(meta, "total_token_count", 0) or 0) if meta else 0,
            )
            log_token_usage(
                logger=logger,
                portal_id=portal_id,
                provider="gemini",
                model=model,
                mode="suggestions",
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                total_tokens=usage.total_tokens,
            )
            return (getattr(response, "text", "") or "").strip(), model
        raise RuntimeError("All models failed while generating suggestions") from last_error

    def _build_tool_declaration(self, reformulate_tool, search_tool) -> types.Tool:
        return types.Tool(
            function_declarations=[
                types.FunctionDeclaration(
                    name=reformulate_tool.__name__,
                    description=inspect.cleandoc(reformulate_tool.__doc__ or ""),
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "standalone_question": types.Schema(
                                type=types.Type.STRING,
                                description="Rewritten self-contained question.",
                            )
                        },
                        required=["standalone_question"],
                    ),
                ),
                types.FunctionDeclaration(
                    name=search_tool.__name__,
                    description=inspect.cleandoc(search_tool.__doc__ or ""),
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "standalone_query": types.Schema(
                                type=types.Type.STRING,
                                description="Complete, standalone documentation search query.",
                            )
                        },
                        required=["standalone_query"],
                    ),
                ),
            ]
        )

    async def _chat_with_tools(self, model, contents, config, tools, on_status=None):
        usage = TokenUsage()
        response = None

        for round_num in range(MAX_TOOL_ROUNDS + 1):
            response = await self.client.aio.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
            meta = getattr(response, "usage_metadata", None)
            if meta is not None:
                usage.prompt_tokens += getattr(meta, "prompt_token_count", 0) or 0
                usage.completion_tokens += getattr(meta, "candidates_token_count", 0) or 0
                usage.total_tokens += getattr(meta, "total_token_count", 0) or 0

            calls = response.function_calls or []
            if not calls or round_num == MAX_TOOL_ROUNDS:
                break

            contents.append(response.candidates[0].content)
            result_parts = []
            for call in calls:
                fn = tools.get(call.name)
                if fn is None:
                    tool_output = {"error": f"Unknown tool: {call.name}"}
                else:
                    try:
                        tool_output = fn(**(call.args or {}))
                    except Exception:
                        logger.exception("Tool %s failed", call.name)
                        tool_output = {"error": "Tool execution failed."}
                result_parts.append(
                    types.Part.from_function_response(
                        name=call.name,
                        response={"result": tool_output},
                    )
                )
            contents.append(types.Content(role="user", parts=result_parts))
            _emit(on_status, "Writing the answer...")

        return response, usage

    async def generate_answer(
        self,
        retriever: BaseRetriever,
        portal_id: str,
        history: list[dict[str, str]],
        question: str,
        static_root: Path | None = None,
        on_status: StatusCallback | None = None,
        last_topic: str = "",
        chat_summary: str = "",
        state_text: str = "",
    ) -> ChatResponse:
        prompt = build_prompt(question, history, chat_summary, state_text)
        response = usage = tracker = None
        used_model = ""

        for index, model in enumerate(self.models):
            if index > 0:
                _emit(on_status, "Primary model unavailable. Switching to the backup model...")

            # Fresh tools / tracker / conversation for every model attempt
            reformulate_tool = make_contextualize_tool(on_status)
            tracker = SearchTracker()
            search_tool = make_search_tool(retriever, tracker, last_topic, on_status)
            tools = {fn.__name__: fn for fn in (reformulate_tool, search_tool)}

            config = types.GenerateContentConfig(
                system_instruction=build_portal_instructions(portal_id),
                tools=[self._build_tool_declaration(reformulate_tool, search_tool)],
                max_output_tokens=self.max_output_tokens,
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            )
            contents = [types.Content(role="user", parts=[types.Part.from_text(text=prompt)])]

            try:
                response, usage = await self._chat_with_tools(model, contents, config, tools, on_status)
                used_model = model
                break
            except Exception as exc:  # API errors, timeouts, network failures
                logger.error("Model %s failed (%s): %s", model, type(exc).__name__, exc)
                response = None

        if response is None:
            return ChatResponse(
                question=question,
                answer=UPSTREAM_ERROR_ANSWER,
                portal_id=portal_id,
                sources=[],
                mode="refusal",
                usage=TokenUsage(),
            )

        text = "" if response.function_calls else (getattr(response, "text", "") or "").strip()

        if not text:
            mode, answer, sources = "refusal", EMPTY_ANSWER, []
        elif text == REFUSAL_ANSWER:
            mode, answer, sources = "refusal", REFUSAL_ANSWER, []
        elif tracker.searches == 0:
            mode, answer, sources = "direct", text, []
        elif not tracker.chunks:
            mode, answer, sources = "refusal", REFUSAL_ANSWER, []
        else:
            mode, answer, sources = "rag", text, build_sources(tracker.chunks, static_root)

        log_token_usage(
            logger=logger,
            portal_id=portal_id,
            provider="gemini",
            model=used_model,
            mode=mode,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
        )

        return ChatResponse(
            question=question,
            answer=answer,
            portal_id=portal_id,
            sources=sources,
            mode=mode,
            usage=usage,
            attempts_used=max(1, tracker.attempts),
            model=used_model,
        )


class OpenAICompatLLMClient(BaseLLMClient):
    """Phase 2 placeholder for openai/gpt-oss-120b (inactive in Phase 1)."""

    def __init__(self) -> None:
        raise NotImplementedError(
            "OpenAICompatLLMClient is reserved for Phase 2. Set LLM_PROVIDER=gemini in .env for Phase 1."
        )

    async def generate_answer(
        self, retriever, portal_id, history, question, static_root=None,
        on_status=None, last_topic="", chat_summary="", state_text="",
    ):
        raise NotImplementedError


def create_llm_client() -> BaseLLMClient:
    if settings.LLM_PROVIDER == "gemini":
        return GeminiLLMClient()
    if settings.LLM_PROVIDER == "openai_compat":
        return OpenAICompatLLMClient()
    raise ValueError(f"Unsupported LLM_PROVIDER: {settings.LLM_PROVIDER}")