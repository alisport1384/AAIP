"""FastAPI Streaming Backend & Persian RTL Web Server for AAIP Phase 6.

Production & 100%-Online Cloud Guarantees:
1. Binds cleanly to `0.0.0.0:7860` (Hugging Face Spaces Docker SDK, Colab, Live Preview).
2. True async SSE streaming (`StreamingResponse`, `text/event-stream`, `X-Accel-Buffering: no`)
   emitting typed events: `session`, `thinking`, `tool_call`, `rag_sources`, `web_sources`,
   `reconciliation`, `calculation`, `answer`, `done`, `error`.
3. `asyncio.Semaphore` acquired INSIDE the streaming generator (bounding active streams
   accurately across their full lifetime) + graceful `asyncio.CancelledError` handling.
4. Security-hardened file upload endpoint (`POST /api/rag/upload`) with chunked size cap,
   extension allowlist, magic-byte/UTF-8 check, and path-traversal immunity.
5. Isolated `create_app(...)` factory for deterministic integration & counterexample testing.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from aaip.app.orchestrator import AAIPAgentOrchestrator, TurnOptions
from aaip.app.rag_manager import (
    DEFAULT_MAX_UPLOAD_BYTES,
    RAGWorkspaceManager,
    UploadValidationError,
)
from aaip.inference.chat_engine import ChatEngineConfig
from aaip.inference.epistemic_runtime import EpistemicRuntimeService
from aaip.inference.session_store import ChatSession, SessionStore
from aaip.reconciler.engine import InformationReconciler
from aaip.tools.calculator import calculate as run_safe_calculator
from aaip.tools.dispatcher import AAIPToolDispatcher
from aaip.web.meta_search import MultiEngineMetaSearch

STATIC_DIR = Path(__file__).resolve().parent / "static"


# ---------------------------------------------------------------------------
# Pydantic Request / Response Contracts
# ---------------------------------------------------------------------------


class CreateSessionRequest(BaseModel):
    title: str | None = Field(default=None, max_length=120)
    default_mode: Literal["auto", "think", "direct"] = "auto"


class UpdateSessionRequest(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=120)
    default_mode: Literal["auto", "think", "direct"] | None = None


class ChatRequest(BaseModel):
    session_id: str | None = Field(default=None, max_length=64)
    message: str = Field(..., min_length=1, max_length=8000)
    mode: Literal["auto", "think", "direct"] = "auto"
    enable_thinking: bool = True
    enable_rag: bool = True
    enable_web: bool = True
    enable_reconcile: bool = True
    enable_calculator: bool = True
    rag_hops: int = Field(default=2, ge=1, le=3)
    web_engines: list[str] | None = None


class IngestTextRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=120)
    text: str = Field(..., min_length=1, max_length=500_000)
    filename: str | None = Field(default=None, max_length=120)


class RagSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=10)
    hops: int = Field(default=2, ge=1, le=3)


class CalculateRequest(BaseModel):
    expression: str = Field(..., min_length=1, max_length=512)
    variables: dict[str, float] | None = None
    precision: int = Field(default=6, ge=0, le=12)


class EpistemicChatRequest(BaseModel):
    session_id: str | None = Field(default=None, max_length=64)
    message: str = Field(..., min_length=1, max_length=8000)
    mode: Literal["default", "disagreement"] = "default"
    max_steps: int = Field(default=15, ge=1, le=15)


class BinaryDiscoveryRequest(BaseModel):
    proposition: str = Field(..., min_length=5, max_length=4000)
    category_slug: str = Field(default="general/epistemic_discovery", max_length=120)
    dry_run: bool | None = None
    max_rounds: int = Field(default=3, ge=1, le=3)


class VaultQueryRequest(BaseModel):
    category_slug: str = Field(default="", max_length=120)
    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)


# ---------------------------------------------------------------------------
# SSE Helpers
# ---------------------------------------------------------------------------


def format_sse_event(event: str, data: dict[str, Any]) -> str:
    """Format one UTF-8 SSE frame with explicit event name and JSON payload."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _resolve_session(store: SessionStore, session_id: str | None) -> ChatSession:
    if not session_id:
        session = ChatSession()
        store.save(session)
        return session
    try:
        return store.load(session_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"شناسه گفتگو نامعتبر است: {exc}") from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="گفتگوی مورد نظر یافت نشد.") from exc


def _preload_docs_if_empty(rag_manager: RAGWorkspaceManager, docs_dir: str | Path | None) -> int:
    """Optionally index seed Markdown/text docs on a fresh workspace."""
    if not docs_dir or rag_manager.list_documents():
        return 0
    root = Path(docs_dir)
    if not root.exists() or not root.is_dir():
        return 0
    loaded_count = 0
    for path in sorted(root.iterdir()):
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".md", ".markdown", ".txt"}:
            continue
        try:
            rag_manager.ingest_existing_file(path)
            loaded_count += 1
        except Exception:
            continue
    return loaded_count


# ---------------------------------------------------------------------------
# FastAPI Application Factory
# ---------------------------------------------------------------------------


def create_app(
    *,
    data_dir: str | Path | None = None,
    web_engine: MultiEngineMetaSearch | None = None,
    rag_manager: RAGWorkspaceManager | None = None,
    orchestrator: AAIPAgentOrchestrator | None = None,
    epistemic_service: EpistemicRuntimeService | None = None,
    chat_config: ChatEngineConfig | None = None,
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
    max_concurrent_streams: int = 8,
    preload_docs_dir: str | Path | None = None,
) -> FastAPI:
    """Create a self-contained, testable AAIP Phase-6 FastAPI application."""
    root_data = Path(
        data_dir
        if data_dir is not None
        else os.getenv("AAIP_DATA_DIR", "/tmp/aaip_runtime_data")
    )
    sessions_dir = root_data / "sessions"
    rag_dir = root_data / "rag"

    session_store = SessionStore(sessions_dir)
    rag_mgr = rag_manager or RAGWorkspaceManager(rag_dir, max_upload_bytes=max_upload_bytes)

    # Preload docs if explicitly passed (or via AAIP_PRELOAD_DOCS env var when data_dir not overridden)
    effective_preload = preload_docs_dir
    if effective_preload is None and data_dir is None:
        env_preload = os.getenv("AAIP_PRELOAD_DOCS", "").strip()
        if env_preload:
            effective_preload = env_preload
    if effective_preload:
        _preload_docs_if_empty(rag_mgr, effective_preload)

    meta_search = web_engine or MultiEngineMetaSearch()
    reconciler = InformationReconciler()
    dispatcher = AAIPToolDispatcher(
        rag_engine=rag_mgr.engine,
        web_engine=meta_search,
        reconciler=reconciler,
    )

    if orchestrator is not None:
        agent = orchestrator
    else:
        agent = AAIPAgentOrchestrator.from_env(
            session_store=session_store,
            dispatcher=dispatcher,
            chat_config=chat_config,
        )

    # Always invalidate RAG query cache immediately whenever docs are uploaded or deleted!
    rag_mgr.register_change_listener(agent.invalidate_rag_cache)

    epistemic_svc = epistemic_service or EpistemicRuntimeService(data_dir=root_data)
    stream_semaphore = asyncio.Semaphore(max(1, int(max_concurrent_streams)))

    app = FastAPI(
        title="AAIP — دستیار هوش مصنوعی فارسی",
        description="Persian Deep-Thinking, Epistemic 6-Step Binary Discovery, 32-Bit Private Vault, Deep Hybrid RAG & Multi-Engine Search App",
        version="2.0.0",
    )

    # Expose handles on app.state for clean inspection & tests
    app.state.data_dir = root_data
    app.state.session_store = session_store
    app.state.rag_manager = rag_mgr
    app.state.dispatcher = dispatcher
    app.state.orchestrator = agent
    app.state.epistemic_service = epistemic_svc

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    # ------------------------------------------------------------------
    # Frontend Root & Health
    # ------------------------------------------------------------------

    @app.get("/", include_in_schema=False)
    async def serve_frontend() -> FileResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Frontend index.html not found.")
        return FileResponse(
            index_path,
            media_type="text/html; charset=utf-8",
            headers={"Cache-Control": "no-cache"},
        )

    @app.get("/health")
    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        rag_stats = rag_mgr.stats()
        configured_engines = [
            name for name, adp in meta_search.adapters.items() if adp.is_configured()
        ]
        return {
            "status": "ok",
            "app": "AAIP",
            "version": "2.0.0",
            "backend_mode": agent.backend_mode,
            "sessions_count": len(session_store.list_sessions()),
            "rag": rag_stats,
            "cache": agent.cache_stats(),
            "configured_web_engines": configured_engines,
            "epistemic": epistemic_svc.status_snapshot(),
        }

    # ------------------------------------------------------------------
    # Continuous Multi-Turn Sessions API
    # ------------------------------------------------------------------

    @app.get("/api/sessions")
    async def list_sessions() -> dict[str, Any]:
        return {"sessions": session_store.list_sessions()}

    @app.post("/api/sessions", status_code=201)
    async def create_session(req: CreateSessionRequest | None = None) -> dict[str, Any]:
        payload = req or CreateSessionRequest()
        session = ChatSession(
            title=(payload.title or "").strip() or "گفتگوی جدید AAIP",
            default_mode=payload.default_mode,
        )
        session_store.save(session)
        return {"session": session.to_dict()}

    @app.get("/api/sessions/{session_id}")
    async def get_session(session_id: str) -> dict[str, Any]:
        session = _resolve_session(session_store, session_id)
        return {"session": session.to_dict()}

    @app.patch("/api/sessions/{session_id}")
    async def update_session(session_id: str, req: UpdateSessionRequest) -> dict[str, Any]:
        session = _resolve_session(session_store, session_id)
        if req.title is not None:
            session.title = req.title.strip()
        if req.default_mode is not None:
            session.default_mode = req.default_mode
        session_store.save(session)
        return {"session": session.to_dict()}

    @app.delete("/api/sessions/{session_id}")
    async def delete_session(session_id: str) -> dict[str, Any]:
        try:
            deleted = session_store.delete(session_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail="گفتگو یافت نشد.")
        return {"deleted": True, "session_id": session_id}

    # ------------------------------------------------------------------
    # Streaming & Non-Streaming Chat API
    # ------------------------------------------------------------------

    @app.post("/api/chat/stream")
    async def chat_stream(req: ChatRequest, request: Request) -> StreamingResponse:
        session = _resolve_session(session_store, req.session_id)
        options = TurnOptions(
            mode=req.mode,
            enable_thinking=req.enable_thinking,
            enable_rag=req.enable_rag,
            enable_web=req.enable_web,
            enable_reconcile=req.enable_reconcile,
            enable_calculator=req.enable_calculator,
            rag_hops=req.rag_hops,
            web_engines=req.web_engines,
        )

        async def _event_stream() -> AsyncGenerator[str, None]:
            # Hold concurrency permit INSIDE the generator for the full stream duration
            async with stream_semaphore:
                try:
                    async for evt in agent.stream_turn(
                        session,
                        req.message,
                        options=options,
                        is_disconnected=request.is_disconnected,
                    ):
                        yield format_sse_event(evt["event"], evt["data"])
                except asyncio.CancelledError:
                    return
                except Exception as exc:
                    yield format_sse_event(
                        "error",
                        {"code": "stream_internal_error", "message": f"خطای داخلی سرور: {exc}"},
                    )

        return StreamingResponse(
            _event_stream(),
            media_type="text/event-stream; charset=utf-8",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/chat")
    async def chat_sync_json(req: ChatRequest) -> JSONResponse:
        """Non-streaming JSON chat endpoint collecting the full structured turn output."""
        session = _resolve_session(session_store, req.session_id)
        options = TurnOptions(
            mode=req.mode,
            enable_thinking=req.enable_thinking,
            enable_rag=req.enable_rag,
            enable_web=req.enable_web,
            enable_reconcile=req.enable_reconcile,
            enable_calculator=req.enable_calculator,
            rag_hops=req.rag_hops,
            web_engines=req.web_engines,
        )

        thinking_parts: list[str] = []
        answer_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        rag_sources: dict[str, Any] | None = None
        web_sources: dict[str, Any] | None = None
        reconciliation: dict[str, Any] | None = None
        calculation: dict[str, Any] | None = None
        done_meta: dict[str, Any] = {}
        session_meta: dict[str, Any] = {}
        error_payload: dict[str, Any] | None = None

        async with stream_semaphore:
            async for evt in agent.stream_turn(session, req.message, options=options):
                et = evt["event"]
                data = evt["data"]
                if et == "session":
                    session_meta = data
                elif et == "thinking":
                    if data.get("delta"):
                        thinking_parts.append(str(data["delta"]))
                elif et == "answer":
                    if data.get("delta"):
                        answer_parts.append(str(data["delta"]))
                elif et == "tool_call" and data.get("status") != "running":
                    tool_calls.append(data)
                elif et == "rag_sources":
                    rag_sources = data
                elif et == "web_sources":
                    web_sources = data
                elif et == "reconciliation":
                    reconciliation = data
                elif et == "calculation":
                    calculation = data
                elif et == "done":
                    done_meta = data
                elif et == "error":
                    error_payload = data

        if error_payload is not None and not answer_parts:
            raise HTTPException(status_code=400, detail=error_payload.get("message", "خطای گفتگو"))

        return JSONResponse(
            {
                "session_id": done_meta.get("session_id", session.session_id),
                "turn_id": done_meta.get("turn_id", len(session.turns)),
                "title": done_meta.get("title", session.title),
                "backend_mode": session_meta.get("backend_mode", agent.backend_mode),
                "thinking_mode_used": session_meta.get("thinking_mode_used", False),
                "thinking": "".join(thinking_parts).strip() or None,
                "answer": "".join(answer_parts).strip(),
                "tool_calls": tool_calls,
                "rag_sources": rag_sources,
                "web_sources": web_sources,
                "reconciliation": reconciliation,
                "calculation": calculation,
                "estimated_prompt_tokens": done_meta.get("estimated_prompt_tokens", 0),
                "context_was_summarized": done_meta.get("context_was_summarized", False),
            }
        )

    # ------------------------------------------------------------------
    # RAG Document Upload, Text Paste & Management API
    # ------------------------------------------------------------------

    @app.get("/api/rag/documents")
    async def list_rag_documents() -> dict[str, Any]:
        return {
            "documents": [d.to_dict() for d in rag_mgr.list_documents()],
            "stats": rag_mgr.stats(),
        }

    @app.post("/api/rag/upload", status_code=201)
    async def upload_rag_document(file: UploadFile = File(...)) -> dict[str, Any]:
        try:
            return await rag_mgr.ingest_upload_stream(file)
        except UploadValidationError as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail={"error_code": exc.error_code, "message": str(exc)},
            ) from exc
        finally:
            await file.close()

    @app.post("/api/rag/text", status_code=201)
    async def ingest_rag_text(req: IngestTextRequest) -> dict[str, Any]:
        try:
            return rag_mgr.ingest_raw_text(
                title=req.title,
                text=req.text,
                filename=req.filename,
            )
        except UploadValidationError as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail={"error_code": exc.error_code, "message": str(exc)},
            ) from exc

    @app.delete("/api/rag/documents/{doc_id}")
    async def delete_rag_document(doc_id: str) -> dict[str, Any]:
        deleted = rag_mgr.delete_document(doc_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="سند مورد نظر یافت نشد.")
        return {"deleted": True, "doc_id": doc_id, "stats": rag_mgr.stats()}

    @app.post("/api/rag/search")
    async def direct_rag_search(req: RagSearchRequest) -> dict[str, Any]:
        return await dispatcher.execute(
            "rag_search",
            {"query": req.query, "top_k": req.top_k, "hops": req.hops},
        )

    # ------------------------------------------------------------------
    # Direct Safe Calculator Utility Endpoint
    # ------------------------------------------------------------------

    @app.post("/api/tools/calculate")
    async def direct_calculate(req: CalculateRequest) -> dict[str, Any]:
        res = run_safe_calculator(
            req.expression,
            variables=req.variables,
            precision=req.precision,
        )
        return res.to_tool_payload()

    # ------------------------------------------------------------------
    # Ultimate End-to-End Epistemic Endpoints (Phases 0-9 Live API)
    # ------------------------------------------------------------------

    @app.get("/api/epistemic/status")
    async def epistemic_status() -> dict[str, Any]:
        return epistemic_svc.status_snapshot()

    @app.get("/api/vault/categories")
    async def vault_list_categories() -> dict[str, Any]:
        return epistemic_svc.vault.kb_list_categories()

    @app.post("/api/vault/query")
    async def vault_query(req: VaultQueryRequest) -> dict[str, Any]:
        return await asyncio.to_thread(
            epistemic_svc.vault.kb_query,
            req.category_slug,
            req.query,
            top_k=req.top_k,
        )

    @app.get("/api/vault/dry-run-log")
    async def vault_dry_run_log(limit: int = 20) -> dict[str, Any]:
        return {
            "ok": True,
            "entries": epistemic_svc.read_dry_run_log(limit=limit),
        }

    @app.post("/api/epistemic/chat/stream")
    async def epistemic_chat_stream(req: EpistemicChatRequest, request: Request) -> StreamingResponse:
        session = _resolve_session(session_store, req.session_id)
        history_msgs: list[dict[str, Any]] = []
        for t in session.turns[-8:]:
            history_msgs.append({"role": "user", "content": t.user_text})
            history_msgs.append({"role": "assistant", "content": t.assistant_answer})

        async def _event_stream() -> AsyncGenerator[str, None]:
            async with stream_semaphore:
                q: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()

                async def _emit(event_name: str, payload: dict[str, Any]) -> None:
                    await q.put((event_name, payload))

                yield format_sse_event(
                    "session",
                    {
                        "session_id": session.session_id,
                        "title": session.title,
                        "backend_mode": epistemic_svc.router.backend_mode,
                        "epistemic_mode": req.mode,
                        "thinking_mode_used": True,
                    },
                )

                async def _runner() -> None:
                    try:
                        turn_res = await epistemic_svc.run_chat_turn(
                            user_message=req.message,
                            history=history_msgs,
                            mode=req.mode,
                            sse_emit=_emit,
                            max_steps=req.max_steps,
                        )
                        saved_answer = turn_res.final_answer
                        if turn_res.stopped_by_ask_user and turn_res.ask_user_payload:
                            saved_answer = f"سوال شفاف‌سازی: {turn_res.ask_user_payload.get('question', '')}"
                        session.add_turn(
                            user_text=req.message,
                            assistant_answer=saved_answer,
                            thinking_mode_used=True,
                            metadata={
                                "epistemic_mode": req.mode,
                                "steps_executed": turn_res.steps_executed,
                                "stopped_by_ask_user": turn_res.stopped_by_ask_user,
                            },
                        )
                        session_store.save(session)
                    except asyncio.CancelledError:
                        return
                    except Exception as exc:
                        await q.put(
                            ("error", {"code": "epistemic_turn_error", "message": f"خطا در حلقه معرفتی: {exc}"})
                        )
                    finally:
                        await q.put(None)

                worker = asyncio.create_task(_runner())
                try:
                    while True:
                        if await request.is_disconnected():
                            worker.cancel()
                            try:
                                await worker
                            except asyncio.CancelledError:
                                pass
                            return
                        try:
                            item = await asyncio.wait_for(q.get(), timeout=0.25)
                        except asyncio.TimeoutError:
                            continue
                        if item is None:
                            break
                        ev_name, ev_data = item
                        if ev_name == "done":
                            ev_data = {
                                **ev_data,
                                "session_id": session.session_id,
                                "title": session.title,
                                "turn_id": len(session.turns),
                            }
                        yield format_sse_event(ev_name, ev_data)
                except asyncio.CancelledError:
                    worker.cancel()
                    try:
                        await worker
                    except asyncio.CancelledError:
                        pass
                    return

        return StreamingResponse(
            _event_stream(),
            media_type="text/event-stream; charset=utf-8",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/epistemic/discover")
    async def epistemic_discover(req: BinaryDiscoveryRequest) -> dict[str, Any]:
        from dataclasses import asdict

        res = await epistemic_svc.run_discovery(
            proposition=req.proposition,
            category_slug=req.category_slug,
            dry_run=req.dry_run,
            max_rounds=req.max_rounds,
        )
        return asdict(res)

    @app.post("/api/epistemic/discover/stream")
    async def epistemic_discover_stream(req: BinaryDiscoveryRequest) -> StreamingResponse:
        async def _stream() -> AsyncGenerator[str, None]:
            async with stream_semaphore:
                q: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()

                async def _emit(ev_name: str, payload: dict[str, Any]) -> None:
                    await q.put((ev_name, payload))

                async def _runner() -> None:
                    try:
                        await epistemic_svc.run_discovery(
                            proposition=req.proposition,
                            category_slug=req.category_slug,
                            dry_run=req.dry_run,
                            max_rounds=req.max_rounds,
                            progress_emit=_emit,
                        )
                    except Exception as exc:
                        await q.put(("error", {"code": "discovery_error", "message": str(exc)}))
                    finally:
                        await q.put(None)

                worker = asyncio.create_task(_runner())
                try:
                    while True:
                        item = await q.get()
                        if item is None:
                            break
                        yield format_sse_event(item[0], item[1])
                except asyncio.CancelledError:
                    worker.cancel()
                    try:
                        await worker
                    except asyncio.CancelledError:
                        pass
                    return

        return StreamingResponse(
            _stream(),
            media_type="text/event-stream; charset=utf-8",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/epistemic/unlock-gate")
    async def epistemic_unlock_gate() -> dict[str, Any]:
        return await epistemic_svc.run_phase9_unlock_diagnostics()

    return app


# Default ASGI app for `uvicorn aaip.app.server:app --host 0.0.0.0 --port 7860`
app = create_app()
