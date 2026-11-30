"""
FastAPI multi-portal Documentation Chatbot backend (Phase 1).
"""

from __future__ import annotations

import asyncio
import json
import re
from contextlib import asynccontextmanager
from typing import Any, Callable

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

from ai_client import build_portal_instructions, create_llm_client
from chat_utils import normalize_query, small_talk_reply
from context_manager import (
    ConversationSummarizer,
    MessageTooLong,
    TokenCounter,
    build_context,
    check_input_size,
    ensure_messages,
    estimate_tokens,
    messages_from_history,
    update_state,
    validate_budget,
)
from config import ALLOWED_PORTALS, settings
from logger_config import get_logger, log_chat_interaction, log_context_budget
from models import (
    SESSION_ID_PATTERN,
    ChatRequest,
    ChatResponse,
    SessionDetail,
    SessionListItem,
    TokenUsage,
)
from pii_masker import mask_history, mask_pii
from rate_limiter import enforce_rate_limit
from security import verify_portal_access, verify_sync_key
from session_store import SessionStore
from store import PortalRegistry
from suggestions import SuggestionService

logger = get_logger(__name__)

registry = PortalRegistry()
llm_client = create_llm_client()
session_store = SessionStore()
suggestion_service = SuggestionService(registry, llm_client)
token_counter = TokenCounter(llm_client)
summarizer = ConversationSummarizer(session_store, llm_client, token_counter)

_SESSION_ID_RE = re.compile(SESSION_ID_PATTERN)


@asynccontextmanager
async def lifespan(app: FastAPI):
    validate_budget()
    if settings.AUTO_SYNC:
        try:
            summary = registry.sync_all()
            logger.info("Startup multi-portal sync complete: %s", summary)
            logger.info("Starter questions: %s", suggestion_service.refresh(summary.keys()))
        except Exception:
            logger.exception("Startup sync failed")
    yield


app = FastAPI(
    title="Multi-Portal Documentation Chatbot",
    version="2.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "X-Portal-Key", "X-Sync-Key"],
)

if registry.static_root.is_dir():
    app.mount("/static", StaticFiles(directory=str(registry.static_root)), name="static")
else:
    logger.warning("Static folder not found at %s", registry.static_root)


@app.get("/api/v1/health")
def health():
    return {
        "status": "ok",
        "llm_provider": settings.LLM_PROVIDER,
        "embedding_model": settings.EMBEDDING_MODEL,
        "retrieval_mode": settings.RETRIEVAL_MODE,
        "portals": {
            pid: {
                "documents": len(registry.get_store(pid).manifest),
                "chunks": len(registry.get_store(pid).records),
            }
            for pid in ALLOWED_PORTALS
        },
    }


@app.post("/api/v1/sync", dependencies=[Depends(verify_sync_key)])
def sync_portals(portal_id: str | None = Query(default=None)):
    """Incrementally sync one portal or all portals from docusaurus/docs/."""
    if portal_id and portal_id not in ALLOWED_PORTALS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid portal_id '{portal_id}'. Allowed: {list(ALLOWED_PORTALS)}",
        )
    summary = registry.sync_all(portal_id=portal_id)
    # Rebuild starter questions for portals whose docs changed (no-op when nothing changed)
    for pid, status in suggestion_service.refresh(summary.keys()).items():
        summary[pid]["suggestions"] = status
    return summary


def _valid_session_id(session_id: str) -> str:
    if not _SESSION_ID_RE.match(session_id or ""):
        raise HTTPException(status_code=400, detail="Invalid session_id format.")
    return session_id


def _last_matched_topic(session: dict[str, Any] | None, history: list[dict[str, str]]) -> str:
    """Most recent earlier question that was answered from the docs (used to rewrite failed searches)."""
    if session:
        for turn in reversed(session.get("turns", [])):
            if turn.get("mode") == "rag":
                return turn.get("question", "")
    for message in reversed(history):
        if message.get("role") == "user":
            return message.get("content", "")
    return ""


async def run_chat(
    request: ChatRequest,
    verified_portal: str,
    on_status: Callable[[str], None] | None = None,
) -> ChatResponse:
    # 1. PII masking BEFORE logging, token counting, retrieval, LLM calls or storage
    masked_question, redacted_types = mask_pii(request.question)
    if redacted_types:
        logger.info("[%s] Masked PII categories in query: %s", verified_portal, redacted_types)
    question = normalize_query(masked_question)

    # 2. Conversation state. The FULL history lives in the session; only a curated slice is sent to the model.
    session = (
        session_store.get(verified_portal, request.session_id) if request.session_id else None
    )
    messages = ensure_messages(session)
    if not messages and request.history:  # stateless client that sends its own history
        messages = messages_from_history(
            mask_history([{"role": t.role, "content": t.content} for t in request.history])
        )
    summary = (session or {}).get("summary", "")
    summary_tokens = int((session or {}).get("summary_tokens") or estimate_tokens(summary))
    summarized_up_to = int((session or {}).get("summarized_up_to", 0) or 0)
    state = update_state((session or {}).get("state"), question)  # exact values kept verbatim

    ctx = None
    estimated_counts = False

    # 3. Small-talk shortcut: no search, no LLM call, no tokens
    reply = small_talk_reply(question, verified_portal)
    if reply is not None:
        response = ChatResponse(
            question=question,
            answer=reply,
            portal_id=verified_portal,
            sources=[],
            mode="direct",
            usage=TokenUsage(),
            attempts_used=0,
            model="",
        )
        user_tokens, assistant_tokens, estimated_counts = estimate_tokens(question), estimate_tokens(reply), True
    else:
        # 4. Real token count of the new message; reject oversized input instead of sending it
        question_tokens = await token_counter.count(question)
        try:
            check_input_size(question_tokens)
        except MessageTooLong as exc:
            raise HTTPException(status_code=413, detail=str(exc))

        system_tokens = await token_counter.system_tokens(
            verified_portal, build_portal_instructions(verified_portal)
        )

        # 5. Prompt = summary + exact values + recent messages (newest -> oldest within HISTORY_BUDGET) + new message
        ctx = build_context(
            messages=messages,
            summarized_up_to=summarized_up_to,
            summary=summary,
            summary_tokens=summary_tokens,
            state=state,
            system_tokens=system_tokens,
            question_tokens=question_tokens,
        )

        # 6. Route strictly to this portal's isolated FAISS + BM25 index
        response = await llm_client.generate_answer(
            retriever=registry.get_store(verified_portal),
            portal_id=verified_portal,
            history=ctx.history,
            question=question,
            static_root=registry.static_root,
            on_status=on_status,
            last_topic=_last_matched_topic(session, ctx.history),
            chat_summary=ctx.summary,
            state_text=ctx.state_text,
        )
        user_tokens = question_tokens
        if response.usage.completion_tokens:
            assistant_tokens = response.usage.completion_tokens
        else:  # refusal / error text that never went through the model
            assistant_tokens, estimated_counts = estimate_tokens(response.answer), True

    response.session_id = request.session_id
    response.pii_redacted = redacted_types

    # 7. Persist the (masked) turn. Every message keeps its token_count so nothing is recounted later.
    if request.session_id:
        try:
            saved = session_store.append_turn(
                verified_portal,
                request.session_id,
                {
                    "question": response.question,
                    "answer": response.answer,
                    "mode": response.mode,
                    "sources": [
                        src.model_dump(include={"document", "chunk_index", "title", "section", "url"})
                        for src in response.sources
                    ],
                    "usage": response.usage.model_dump(),
                    "model": response.model,
                    "attempts_used": response.attempts_used,
                    "pii_redacted": redacted_types,
                },
                user_tokens=user_tokens,
                assistant_tokens=assistant_tokens,
                state=state,
                estimated=estimated_counts,
            )
            # 8. Fold messages that fell out of the budget into the summary, in the background
            if build_context(
                messages=ensure_messages(saved),
                summarized_up_to=int(saved.get("summarized_up_to", 0) or 0),
                summary=saved.get("summary", ""),
                summary_tokens=int(saved.get("summary_tokens", 0) or 0),
                state=state,
                system_tokens=0,
                question_tokens=0,
            ).needs_summary:
                summarizer.schedule(verified_portal, request.session_id)
        except Exception:
            logger.exception("Could not save session %s", request.session_id)

    # 9. Log token budget per request (system / summary / history / output) and the PII-masked chat
    if ctx is not None:
        log_context_budget(
            logger,
            verified_portal,
            request.session_id,
            window=settings.MODEL_CONTEXT_WINDOW,
            reserved_for_output=settings.RESERVED_FOR_OUTPUT,
            system_tokens=ctx.system_tokens,
            summary_tokens=ctx.summary_tokens,
            state_tokens=ctx.state_tokens,
            history_tokens=ctx.history_tokens,
            history_messages=len(ctx.history),
            question_tokens=ctx.question_tokens,
            estimated_total=ctx.total_estimate,
            output_tokens=response.usage.completion_tokens,
            actual_prompt_tokens=response.usage.prompt_tokens,
        )
    log_chat_interaction(
        logger=logger,
        portal_id=verified_portal,
        masked_question=response.question,
        answer=response.answer,
        mode=response.mode,
        citation_urls=[src.url for src in response.sources if src.url],
        pii_redacted=redacted_types,
    )
    return response


@app.post("/api/v1/chat", response_model=ChatResponse, dependencies=[Depends(enforce_rate_limit)])
async def chat(
    request: ChatRequest,
    x_portal_key: str | None = Header(default=None, alias="X-Portal-Key"),
):
    verified_portal = verify_portal_access(request.portal_id, x_portal_key)
    return await run_chat(request, verified_portal)


def _sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@app.post("/api/v1/chat/stream", dependencies=[Depends(enforce_rate_limit)])
async def chat_stream(
    request: ChatRequest,
    x_portal_key: str | None = Header(default=None, alias="X-Portal-Key"),
):
    """Same as /chat, but streams progress as server-sent events: status... answer, done."""
    # Auth/validation errors are raised here, BEFORE the stream starts, so clients get a real 4xx.
    verified_portal = verify_portal_access(request.portal_id, x_portal_key)

    async def event_stream():
        queue: asyncio.Queue[str] = asyncio.Queue()
        task = asyncio.create_task(run_chat(request, verified_portal, on_status=queue.put_nowait))
        try:
            yield _sse({"type": "status", "message": "Searching documentation..."})
            while not task.done() or not queue.empty():
                try:
                    message = await asyncio.wait_for(queue.get(), timeout=0.2)
                    yield _sse({"type": "status", "message": message})
                except asyncio.TimeoutError:
                    continue

            try:
                result = task.result()
                yield _sse({"type": "answer", **result.model_dump()})
            except HTTPException as exc:  # e.g. message too long
                yield _sse({"type": "error", "message": str(exc.detail)})
            except Exception:
                logger.exception("Streaming chat failed")
                yield _sse({"type": "error", "message": "The documentation assistant is temporarily unavailable. Please try again shortly."})
            yield _sse({"type": "done"})
        finally:
            if not task.done():  # client disconnected mid-answer
                task.cancel()

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------------------
# Saved chat sessions (isolated per portal, protected by the same X-Portal-Key)
# ---------------------------------------------------------------------------

@app.get(
    "/api/v1/sessions",
    response_model=list[SessionListItem],
    dependencies=[Depends(enforce_rate_limit)],
)
def list_sessions(
    portal_id: str = Query(...),
    x_portal_key: str | None = Header(default=None, alias="X-Portal-Key"),
):
    verified_portal = verify_portal_access(portal_id, x_portal_key)
    return session_store.list(verified_portal)


@app.get(
    "/api/v1/sessions/{session_id}",
    response_model=SessionDetail,
    dependencies=[Depends(enforce_rate_limit)],
)
def get_session(
    session_id: str,
    portal_id: str = Query(...),
    x_portal_key: str | None = Header(default=None, alias="X-Portal-Key"),
):
    verified_portal = verify_portal_access(portal_id, x_portal_key)
    session = session_store.get(verified_portal, _valid_session_id(session_id))
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    return session


@app.get(
    "/api/v1/sessions/{session_id}/tokens",
    dependencies=[Depends(enforce_rate_limit)],
)
def get_session_tokens(
    session_id: str,
    portal_id: str = Query(...),
    x_portal_key: str | None = Header(default=None, alias="X-Portal-Key"),
):
    verified_portal = verify_portal_access(portal_id, x_portal_key)
    session = session_store.get(verified_portal, _valid_session_id(session_id))
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    turns = session.get("turns", [])
    totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    for turn in turns:
        for key in totals:
            totals[key] += int(turn.get("usage", {}).get(key, 0) or 0)
    return {
        "session_id": session["session_id"],
        "title": session.get("title", ""),
        "totals": totals,
        "turns": [
            {
                "turn_id": t.get("turn_id"),
                "question": t.get("question", ""),
                "mode": t.get("mode", ""),
                "model": t.get("model", ""),
                "usage": t.get("usage", {}),
            }
            for t in turns
        ],
    }


@app.get("/api/v1/suggestions", dependencies=[Depends(enforce_rate_limit)])
def get_suggestions(
    portal_id: str = Query(...),
    x_portal_key: str | None = Header(default=None, alias="X-Portal-Key"),
):
    """Starter questions + one-line description generated from the portal's docs."""
    verified_portal = verify_portal_access(portal_id, x_portal_key)
    data = suggestion_service.load(verified_portal)
    if not data:
        raise HTTPException(status_code=404, detail="No suggestions generated yet.")
    return {
        "portal_id": verified_portal,
        "description": data.get("description", ""),
        "questions": data.get("questions", []),
        "generated_at": data.get("generated_at", ""),
    }


@app.delete(
    "/api/v1/sessions/{session_id}",
    dependencies=[Depends(enforce_rate_limit)],
)
def delete_session(
    session_id: str,
    portal_id: str = Query(...),
    x_portal_key: str | None = Header(default=None, alias="X-Portal-Key"),
):
    verified_portal = verify_portal_access(portal_id, x_portal_key)
    if not session_store.delete(verified_portal, _valid_session_id(session_id)):
        raise HTTPException(status_code=404, detail="Session not found.")
    return {"deleted": session_id}
