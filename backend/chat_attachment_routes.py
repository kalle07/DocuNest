"""Per-chat temporary PDF/TXT attachment endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

from .api_models.chat import ChatAttachmentModeRequest
from .chat_attachments import (
    delete_chat_attachment_data,
    install_extracted_text_attachment,
    install_staged_attachment,
    load_chat_attachment,
    public_attachment_metadata,
    set_attachment_mode,
    MAX_ATTACHMENT_BYTES,
)
from .session import get_session_store
from .model_runtime import generation_lock, _runtime_system_prompt_lock

router = APIRouter()


def _enable_knowledge_for_pinned_attachment(application: Any, chat_id: str) -> None:
    """Enable this chat's Knowledge mode and discard its prompt override.

    A full-text pinned attachment is treated as an active document source. The
    Knowledge instruction must therefore match Knowledge-ON behavior. Preserve
    the chat's library, selections, reranker and Top-K settings while changing
    only the enabled flag.
    """
    knowledge = getattr(application.state, "knowledge", None)
    if knowledge is None:
        raise RuntimeError("The Knowledge settings service is unavailable.")

    settings_getter = getattr(knowledge, "get_chat_settings", None)
    if not callable(settings_getter):
        settings_getter = getattr(getattr(knowledge, "store", None), "get_chat_settings", None)
    settings_saver = getattr(knowledge, "save_chat_settings", None)
    if not callable(settings_saver):
        settings_saver = getattr(getattr(knowledge, "store", None), "save_chat_settings", None)
    if not callable(settings_getter) or not callable(settings_saver):
        raise RuntimeError("The Knowledge chat-settings API is unavailable.")

    settings = dict(settings_getter(chat_id) or {})
    if not bool(settings.get("enabled")):
        settings["enabled"] = True
        settings_saver(chat_id, settings)

    # Clear only after Knowledge-ON has been persisted. The next prompt read
    # will compose the model template with the Knowledge-ON default instruction.
    with _runtime_system_prompt_lock(application):
        prompt_sessions = getattr(application.state, "system_prompt_sessions", None)
        if isinstance(prompt_sessions, dict):
            prompt_sessions.pop(chat_id, None)


def _get_chat(request: Request, chat_id: str) -> dict[str, Any]:
    """Return chat metadata or reject attachment access to an unknown chat."""
    try:
        chat = get_session_store(request.app).get_chat_metadata(chat_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if chat is None:
        raise HTTPException(status_code=404, detail="Chat not found.")
    return chat


@router.get("/api/chats/{chat_id}/attachments")
def get_chat_attachment(chat_id: str, request: Request) -> dict[str, Any]:
    """Return the active chat's temporary attachment metadata, if any."""
    _get_chat(request, chat_id)
    metadata = load_chat_attachment(chat_id)
    return {"attachment": public_attachment_metadata(metadata)}


@router.post("/api/chats/{chat_id}/attachments")
def upload_chat_attachment(
    chat_id: str,
    request: Request,
    file: UploadFile = File(...),
    message: str | None = Form(default=None, max_length=100_000),
) -> dict[str, Any]:
    """Parse one PDF/TXT and pin it or leave it pending based on context budget."""
    _get_chat(request, chat_id)
    if not generation_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Stop generation before changing chat attachments.")
    try:
        try:
            result = install_staged_attachment(
                chat_id, file.filename or "document.txt", file.file, request.app,
                pending_message=message,
            )
            if (result.get("attachment") or {}).get("mode") == "pinned":
                _enable_knowledge_for_pinned_attachment(request.app, chat_id)
            return result
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Could not prepare the chat attachment: {type(exc).__name__}: {exc}",
            ) from exc
    finally:
        generation_lock.release()


@router.post("/api/chats/{chat_id}/attachments/from-knowledge/{document_id}")
def attach_knowledge_document_to_chat(
    chat_id: str,
    document_id: str,
    request: Request,
    message: str | None = Form(default=None, max_length=100_000),
) -> dict[str, Any]:
    """Snapshot a permanent Knowledge document into this chat and assess full-text fit."""
    _get_chat(request, chat_id)
    if not generation_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Stop generation before changing chat attachments.")
    try:
        knowledge = getattr(request.app.state, "knowledge", None)
        if knowledge is None:
            raise HTTPException(status_code=503, detail="The Knowledge Library service is unavailable.")
        try:
            settings = knowledge.get_chat_settings(chat_id)
            library_id = str((settings or {}).get("library_id") or "")
            if not library_id:
                raise HTTPException(
                    status_code=409,
                    detail="Select a Knowledge Library for this chat before pinning one of its documents.",
                )
            with knowledge.store._connection() as connection:
                document = connection.execute(
                    "SELECT d.* FROM documents d WHERE d.id=? AND ("
                    "EXISTS (SELECT 1 FROM library_documents ld "
                    "WHERE ld.document_id=d.id AND ld.library_id=?) OR "
                    "EXISTS (SELECT 1 FROM topic_documents td JOIN topics t ON t.id=td.topic_id "
                    "WHERE td.document_id=d.id AND t.library_id=?))",
                    (document_id, library_id, library_id),
                ).fetchone()
                if document is None:
                    raise HTTPException(
                        status_code=404,
                        detail="This document is not part of the Knowledge Library selected for the current chat.",
                    )
                ready_profile = connection.execute(
                    "SELECT 1 FROM document_index_profiles WHERE document_id=? "
                    "AND index_status='ready' AND active_index_version IS NOT NULL LIMIT 1",
                    (document_id,),
                ).fetchone()
            if ready_profile is None:
                raise HTTPException(
                    status_code=409,
                    detail="Embed this document in the Knowledge Library before pinning it to a chat.",
                )
            text_path = Path(str(document["text_path"] or "")).expanduser()
            try:
                text_path = text_path.resolve(strict=True)
            except (OSError, RuntimeError) as exc:
                raise HTTPException(
                    status_code=409,
                    detail="The document's parsed text is missing. Re-parse it in the Knowledge Library first.",
                ) from exc
            if not text_path.is_file() or text_path.stat().st_size > MAX_ATTACHMENT_BYTES:
                raise HTTPException(
                    status_code=409,
                    detail="The parsed text is missing or exceeds the 100 MiB chat attachment limit.",
                )
            extracted_text = text_path.read_text(encoding="utf-8-sig", errors="replace")
            filename = Path(str(document["source_path"] or text_path.name)).name
            result = install_extracted_text_attachment(
                chat_id,
                filename,
                extracted_text,
                request.app,
                source_document_id=document_id,
                source_sha256=str(document["source_sha256"] or document["parsed_sha256"] or ""),
                pending_message=message,
            )
            if (result.get("attachment") or {}).get("mode") == "pinned":
                _enable_knowledge_for_pinned_attachment(request.app, chat_id)
            return result
        except HTTPException:
            raise
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Could not pin the Knowledge document to this chat: {type(exc).__name__}: {exc}",
            ) from exc
    finally:
        generation_lock.release()


@router.put("/api/chats/{chat_id}/attachments")
def update_chat_attachment_mode(
    chat_id: str,
    body: ChatAttachmentModeRequest,
    request: Request,
) -> dict[str, Any]:
    """Pin the complete text after a new budget check or embed it temporarily."""
    _get_chat(request, chat_id)
    if not generation_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Stop generation before changing chat attachments.")
    try:
        try:
            attachment = set_attachment_mode(
                chat_id, body.mode, request.app, pending_message=body.message
            )
            if body.mode == "pinned":
                _enable_knowledge_for_pinned_attachment(request.app, chat_id)
            return {"attachment": attachment}
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Could not update the chat attachment: {type(exc).__name__}: {exc}",
            ) from exc
    finally:
        generation_lock.release()


@router.delete("/api/chats/{chat_id}/attachments")
def remove_chat_attachment(chat_id: str, request: Request) -> dict[str, Any]:
    """Remove all temporary data belonging to the current chat attachment."""
    _get_chat(request, chat_id)
    if not generation_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Stop generation before removing chat attachments.")
    try:
        return {"attachment_cleanup": delete_chat_attachment_data(chat_id)}
    finally:
        generation_lock.release()
