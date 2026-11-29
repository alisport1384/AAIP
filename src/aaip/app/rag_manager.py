"""Security-hardened persistent RAG Workspace & Document Upload Manager (AAIP Phase 6).

Security & Reliability Guarantees:
1. Extension allowlist strictly matching Phase-3 loaders (`.md`, `.markdown`, `.txt`,
   `.json`, `.jsonl`, `.pdf`, `.docx`) — rejects executable/web files (`.py`, `.html`,
   `.js`, `.svg`, `.sh`, etc.) with HTTP 415.
2. Streaming chunked upload reader enforcing `max_upload_bytes` (default 10 MiB) WHILE
   reading, deleting any partial file immediately on overflow (HTTP 413) so memory cannot
   be exhausted.
3. Strict path-traversal defense: extracts basename across both POSIX & Windows paths
   (`PureWindowsPath`), generates a UUID-prefixed safe storage filename, and asserts
   `dest.resolve().is_relative_to(upload_dir.resolve())`.
4. Content & magic-byte validation: PDF must start with `%PDF-`, DOCX with `PK\\x03\\x04`,
   and text-based files must reject NUL bytes and decode as valid UTF-8.
5. Atomic persistence (`documents_manifest.json` + `rag_index.json`) with clean document
   deletion that removes chunks & hashes and rebuilds BM25 + dense index deterministically.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from typing import Any, Final

from aaip.rag.engine import DeepHybridRAGEngine, RAGConfig
from aaip.rag.loaders import SUPPORTED_EXTENSIONS, load_document

DEFAULT_MAX_UPLOAD_BYTES: Final[int] = 10 * 1024 * 1024  # 10 MiB
UPLOAD_READ_CHUNK_BYTES: Final[int] = 256 * 1024         # 256 KiB

_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9\u0600-\u06FF._-]+")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class UploadValidationError(ValueError):
    """Structured upload error mapped to HTTP status codes (400 / 413 / 415 / 422)."""

    def __init__(self, message: str, *, status_code: int = 400, error_code: str = "invalid_upload") -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code


@dataclass
class ManagedDocument:
    """Metadata record persisted in `documents_manifest.json`."""

    doc_id: str
    title: str
    original_filename: str
    stored_filename: str
    doc_type: str
    language: str
    size_bytes: int
    content_hash: str
    num_chunks: int
    uploaded_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ManagedDocument:
        return cls(
            doc_id=str(data["doc_id"]),
            title=str(data.get("title", "")),
            original_filename=str(data.get("original_filename", "")),
            stored_filename=str(data["stored_filename"]),
            doc_type=str(data.get("doc_type", "txt")),
            language=str(data.get("language", "fa")),
            size_bytes=int(data.get("size_bytes", 0)),
            content_hash=str(data.get("content_hash", "")),
            num_chunks=int(data.get("num_chunks", 0)),
            uploaded_at=str(data.get("uploaded_at", _utc_now_iso())),
        )


def sanitize_upload_filename(original_name: str | None) -> tuple[str, str]:
    """Return `(safe_display_name, lower_extension)` preventing path traversal attacks."""
    raw = (original_name or "").strip()
    if not raw:
        raise UploadValidationError(
            "نام فایل ارسال نشده است.", status_code=422, error_code="missing_filename"
        )

    # Strip BOTH Windows (`..\\..\\`) and POSIX (`../../`) path components
    base = Path(PureWindowsPath(raw).name).name
    if not base or base in {".", ".."}:
        raise UploadValidationError(
            "نام فایل نامعتبر است.", status_code=400, error_code="invalid_filename"
        )

    ext = Path(base).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise UploadValidationError(
            f"فرمت فایل «{ext or 'بدون پسوند'}» پشتیبانی نمی‌شود. فرمت‌های مجاز: {allowed}",
            status_code=415,
            error_code="unsupported_media_type",
        )

    stem = _SAFE_STEM_RE.sub("_", Path(base).stem).strip("._-") or "document"
    stem = stem[:80]
    return f"{stem}{ext}", ext


def validate_file_content(file_path: Path, ext: str) -> None:
    """Validate magic bytes for binary docs and clean UTF-8 encoding for text docs."""
    with file_path.open("rb") as fh:
        head = fh.read(8192)

    if not head:
        raise UploadValidationError(
            "فایل خالی است و محتوایی برای نمایه‌سازی ندارد.",
            status_code=400,
            error_code="empty_file",
        )

    if ext == ".pdf":
        if not head.startswith(b"%PDF-"):
            raise UploadValidationError(
                "محتوای فایل با ساختار معتبر PDF مطابقت ندارد.",
                status_code=415,
                error_code="invalid_pdf_magic",
            )
        return

    if ext == ".docx":
        if not head.startswith(b"PK\x03\x04"):
            raise UploadValidationError(
                "محتوای فایل با ساختار معتبر DOCX (OOXML) مطابقت ندارد.",
                status_code=415,
                error_code="invalid_docx_magic",
            )
        return

    # Text / Markdown / JSON / JSONL checks
    if b"\x00" in head:
        raise UploadValidationError(
            "فایل متنی حاوی بایت‌های باینری غیرمجاز است.",
            status_code=415,
            error_code="binary_in_text_file",
        )
    try:
        file_path.read_bytes().decode("utf-8")
    except UnicodeDecodeError as exc:
        raise UploadValidationError(
            "کدگذاری فایل متنی باید UTF-8 معتبر باشد.",
            status_code=400,
            error_code="invalid_utf8",
        ) from exc


class RAGWorkspaceManager:
    """Thread-safe persistent document store & DeepHybridRAGEngine coordinator."""

    def __init__(
        self,
        workspace_dir: str | Path,
        *,
        rag_config: RAGConfig | None = None,
        max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
    ) -> None:
        self.root = Path(workspace_dir)
        self.upload_dir = self.root / "uploads"
        self.index_dir = self.root / "index"
        self.manifest_path = self.root / "documents_manifest.json"
        self.max_upload_bytes = max_upload_bytes
        self._lock = threading.RLock()
        self._change_listeners: list[Any] = []

        self.root.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.index_dir.mkdir(parents=True, exist_ok=True)

        self._rag_config = rag_config or RAGConfig()
        self._docs: dict[str, ManagedDocument] = {}
        self.engine = self._load_or_init_engine()
        self._load_manifest()

    def register_change_listener(self, callback: Any) -> None:
        """Register a zero-arg callback fired whenever documents are indexed or deleted."""
        with self._lock:
            self._change_listeners.append(callback)

    def _notify_change_locked(self) -> None:
        for cb in list(self._change_listeners):
            try:
                cb()
            except Exception:
                continue

    def _load_or_init_engine(self) -> DeepHybridRAGEngine:
        idx_file = self.index_dir / "rag_index.json"
        if idx_file.exists():
            try:
                return DeepHybridRAGEngine.load(self.index_dir)
            except Exception:
                # Corrupted or incompatible index -> rebuild cleanly from manifest below
                pass
        return DeepHybridRAGEngine(config=self._rag_config)

    def _load_manifest(self) -> None:
        if not self.manifest_path.exists():
            return
        try:
            raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            for item in raw.get("documents", []):
                doc = ManagedDocument.from_dict(item)
                if (self.upload_dir / doc.stored_filename).exists():
                    self._docs[doc.doc_id] = doc
        except Exception:
            self._docs = {}

        # If manifest has files but index is empty (e.g. fresh recovery), rebuild automatically
        if self._docs and self.engine.num_chunks == 0:
            self._rebuild_index_locked()

    def _save_manifest_locked(self) -> None:
        payload = {
            "version": 1,
            "updated_at": _utc_now_iso(),
            "documents": [d.to_dict() for d in self.list_documents()],
        }
        tmp = self.manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.manifest_path)

    def _safe_dest_path(self, stored_filename: str) -> Path:
        dest = (self.upload_dir / stored_filename).resolve()
        if not dest.is_relative_to(self.upload_dir.resolve()):
            raise UploadValidationError(
                "مسیر ذخیره‌سازی خارج از پوشه مجاز است.",
                status_code=400,
                error_code="path_traversal_blocked",
            )
        return dest

    def _index_saved_file_locked(
        self,
        dest: Path,
        *,
        original_filename: str,
        ext: str,
        title_override: str | None = None,
    ) -> dict[str, Any]:
        """Validate, load, deduplicate, index, and persist a file already written to `dest`."""
        try:
            validate_file_content(dest, ext)
            loaded = load_document(dest)
        except UploadValidationError:
            dest.unlink(missing_ok=True)
            raise
        except ImportError as exc:
            dest.unlink(missing_ok=True)
            raise UploadValidationError(
                f"کتابخانه مورد نیاز برای خواندن فایل {ext} نصب نیست: {exc}",
                status_code=422,
                error_code="missing_parser_dependency",
            ) from exc
        except Exception as exc:
            dest.unlink(missing_ok=True)
            raise UploadValidationError(
                f"خواندن یا پردازش سند با خطا مواجه شد: {exc}",
                status_code=400,
                error_code="document_parse_failed",
            ) from exc

        if not loaded.text.strip():
            dest.unlink(missing_ok=True)
            raise UploadValidationError(
                "متن قابل استخراجی در این سند یافت نشد.",
                status_code=400,
                error_code="empty_extracted_text",
            )

        # Deduplicate by normalized content SHA-256
        for existing in self._docs.values():
            if existing.content_hash == loaded.content_hash:
                dest.unlink(missing_ok=True)
                return {
                    "status": "duplicate",
                    "document": existing.to_dict(),
                    "added_chunks": 0,
                    "total_chunks": self.engine.num_chunks,
                }

        # Preserve clean human-readable source name for RAG citations (`[RAG-1] source`)
        loaded.source = original_filename
        if title_override and title_override.strip():
            loaded.title = title_override.strip()[:120]

        stats = self.engine.add_documents([loaded])
        if stats["added_chunks"] == 0:
            dest.unlink(missing_ok=True)
            raise UploadValidationError(
                "سند تکراری است یا قطعه قابل نمایه‌سازی تولید نکرد.",
                status_code=400,
                error_code="no_chunks_produced",
            )

        doc_record = ManagedDocument(
            doc_id=loaded.doc_id,
            title=loaded.title or original_filename,
            original_filename=original_filename,
            stored_filename=dest.name,
            doc_type=loaded.doc_type,
            language=loaded.language,
            size_bytes=dest.stat().st_size,
            content_hash=loaded.content_hash,
            num_chunks=stats["added_chunks"],
            uploaded_at=_utc_now_iso(),
        )
        self._docs[doc_record.doc_id] = doc_record
        self.engine.save(self.index_dir)
        self._save_manifest_locked()
        self._notify_change_locked()

        return {
            "status": "indexed",
            "document": doc_record.to_dict(),
            "added_chunks": stats["added_chunks"],
            "total_chunks": self.engine.num_chunks,
        }

    async def ingest_upload_stream(self, upload_file: Any) -> dict[str, Any]:
        """Stream an incoming FastAPI `UploadFile` to disk with live size cap enforcement."""
        safe_display, ext = sanitize_upload_filename(getattr(upload_file, "filename", None))
        stored_name = f"{uuid.uuid4().hex[:10]}_{safe_display}"
        dest = self._safe_dest_path(stored_name)

        total_bytes = 0
        try:
            with dest.open("wb") as out:
                while True:
                    chunk = await upload_file.read(UPLOAD_READ_CHUNK_BYTES)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > self.max_upload_bytes:
                        out.close()
                        dest.unlink(missing_ok=True)
                        limit_mb = self.max_upload_bytes / (1024 * 1024)
                        raise UploadValidationError(
                            f"حجم فایل از سقف مجاز ({limit_mb:.1f} مگابایت) بیشتر است.",
                            status_code=413,
                            error_code="file_too_large",
                        )
                    out.write(chunk)
        except UploadValidationError:
            raise
        except Exception as exc:
            dest.unlink(missing_ok=True)
            raise UploadValidationError(
                f"خطا در دریافت فایل آپلودشده: {exc}",
                status_code=400,
                error_code="upload_read_failed",
            ) from exc

        if total_bytes == 0:
            dest.unlink(missing_ok=True)
            raise UploadValidationError(
                "فایل آپلودشده خالی است.",
                status_code=400,
                error_code="empty_file",
            )

        with self._lock:
            return self._index_saved_file_locked(
                dest,
                original_filename=safe_display,
                ext=ext,
            )

    def ingest_raw_text(
        self,
        *,
        title: str,
        text: str,
        filename: str | None = None,
    ) -> dict[str, Any]:
        """Store and index pasted Persian/English Markdown or plain text (browser-only UX)."""
        clean_title = (title or "").strip() or "سند متنی کاربر"
        raw_text = (text or "").strip()
        if not raw_text:
            raise UploadValidationError(
                "متن سند نمی‌تواند خالی باشد.",
                status_code=400,
                error_code="empty_text",
            )
        encoded = raw_text.encode("utf-8")
        if len(encoded) > self.max_upload_bytes:
            raise UploadValidationError(
                "متن ارسالی از سقف مجاز حجم بیشتر است.",
                status_code=413,
                error_code="text_too_large",
            )

        candidate_name = filename or f"{clean_title}.md"
        if not Path(candidate_name).suffix:
            candidate_name = f"{candidate_name}.md"
        safe_display, ext = sanitize_upload_filename(candidate_name)
        stored_name = f"{uuid.uuid4().hex[:10]}_{safe_display}"
        dest = self._safe_dest_path(stored_name)

        with self._lock:
            dest.write_bytes(encoded)
            return self._index_saved_file_locked(
                dest,
                original_filename=safe_display,
                ext=ext,
                title_override=clean_title,
            )

    def ingest_existing_file(self, path: str | Path) -> dict[str, Any]:
        """Copy and index an existing local/repo document (e.g. for preloading docs/)."""
        src = Path(path)
        if not src.exists() or not src.is_file():
            raise FileNotFoundError(f"Source file not found: {src}")
        safe_display, ext = sanitize_upload_filename(src.name)
        raw_bytes = src.read_bytes()
        if len(raw_bytes) > self.max_upload_bytes:
            raise UploadValidationError("File exceeds max_upload_bytes", status_code=413)
        stored_name = f"{uuid.uuid4().hex[:10]}_{safe_display}"
        dest = self._safe_dest_path(stored_name)
        with self._lock:
            dest.write_bytes(raw_bytes)
            return self._index_saved_file_locked(
                dest,
                original_filename=safe_display,
                ext=ext,
            )

    def _rebuild_index_locked(self) -> None:
        """Deterministically rebuild BM25 + dense vectors from all surviving managed documents."""
        fresh_engine = DeepHybridRAGEngine(config=self._rag_config)
        surviving: dict[str, ManagedDocument] = {}

        for doc_id, rec in list(self._docs.items()):
            path = self.upload_dir / rec.stored_filename
            if not path.exists():
                continue
            try:
                loaded = load_document(path)
                loaded.source = rec.original_filename
                if rec.title:
                    loaded.title = rec.title
                stats = fresh_engine.add_documents([loaded])
                rec.num_chunks = stats["added_chunks"]
                surviving[loaded.doc_id] = ManagedDocument(
                    doc_id=loaded.doc_id,
                    title=rec.title,
                    original_filename=rec.original_filename,
                    stored_filename=rec.stored_filename,
                    doc_type=loaded.doc_type,
                    language=loaded.language,
                    size_bytes=path.stat().st_size,
                    content_hash=loaded.content_hash,
                    num_chunks=stats["added_chunks"],
                    uploaded_at=rec.uploaded_at,
                )
            except Exception:
                continue

        self._docs = surviving
        # Swap internal engine state in-place so existing references (e.g. AAIPToolDispatcher) stay live!
        self.engine._chunks = fresh_engine._chunks
        self.engine._chunk_by_id = fresh_engine._chunk_by_id
        self.engine._vectors = fresh_engine._vectors
        self.engine._doc_hashes = fresh_engine._doc_hashes
        self.engine._bm25 = fresh_engine._bm25
        self.engine.save(self.index_dir)
        self._save_manifest_locked()

    def delete_document(self, doc_id: str) -> bool:
        """Delete a document and atomically rebuild the RAG index so zero stale chunks remain."""
        cleaned = "".join(ch for ch in doc_id if ch.isalnum() or ch in ("-", "_"))
        if not cleaned or cleaned != doc_id:
            return False
        with self._lock:
            rec = self._docs.pop(doc_id, None)
            if rec is None:
                return False
            path = self._safe_dest_path(rec.stored_filename)
            path.unlink(missing_ok=True)
            self._rebuild_index_locked()
            self._notify_change_locked()
            return True

    def list_documents(self) -> list[ManagedDocument]:
        with self._lock:
            docs = list(self._docs.values())
        docs.sort(key=lambda d: d.uploaded_at, reverse=True)
        return docs

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "num_documents": len(self._docs),
                "num_chunks": self.engine.num_chunks,
                "embedder_id": self.engine.embedder.embedder_id,
                "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
                "max_upload_mb": round(self.max_upload_bytes / (1024 * 1024), 2),
            }
