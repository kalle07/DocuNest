"""Chat, folder, history and message mutation API routes."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request

from .api_models.session import (
    ChatCreateRequest, ChatRenameRequest, FolderCreateRequest, FolderRenameRequest,
    LibraryTransferRequest, MessageMutationRequest,
)
from .model_runtime import generation_lock
from .session import get_session_store
from .knowledge_routes.common import _knowledge_service
from .settings_routes import _discard_session_system_prompts
from .chat_routes import _message_storage_index, _clear_turn_retrieval_metadata
from .chat_attachments import copy_chat_attachment_data, delete_chat_attachment_data

router = APIRouter()

def _add_legacy_plagiarism_phrase_highlights(findings: Any) -> Any:
    """Add phrase ranges to older saved comparison results when missing."""
    from .knowledge_retrieval.plagiarism import ensure_plagiarism_phrase_highlights

    return ensure_plagiarism_phrase_highlights(findings)


def _session_store(application: Any) -> Any:
    """Resolve the one SessionStore owned by the application."""
    try:
        return get_session_store(application)
    except AttributeError as exc:
        raise HTTPException(status_code=503, detail="Session storage is not initialized.") from exc

@router.get("/api/chats")
def list_chats(request: Request, legacy_session_id: str | None = None) -> dict[str, Any]:
    """Return the persistent chat/folder tree and migrate an existing browser ID."""
    session_store = _session_store(request.app)
    if legacy_session_id:
        try:
            session_store.ensure_chat(legacy_session_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    return session_store.list_library()

@router.post("/api/chats")
def create_chat(request: Request, body: ChatCreateRequest) -> dict[str, Any]:
    """Create an empty chat at the root or inside a selected folder."""
    session_store = _session_store(request.app)
    try:
        chat = session_store.create_chat(folder_id=body.folder_id, title=body.title)
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"chat": chat}

@router.patch("/api/chats/{chat_id}")
def rename_chat(request: Request, chat_id: str, body: ChatRenameRequest) -> dict[str, Any]:
    """Rename a chat without changing its conversation history."""
    session_store = _session_store(request.app)
    try:
        chat = session_store.rename_chat(chat_id, body.title)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"chat": chat}

@router.delete("/api/chats/{chat_id}")
def delete_chat(chat_id: str, request: Request) -> dict[str, Any]:
    """Delete one conversation and its stored history."""
    session_store = _session_store(request.app)
    if not generation_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Stop generation before deleting a chat.")
    try:
        try:
            result = session_store.delete_chat(chat_id)
            _discard_session_system_prompts(request.app, [chat_id])
            # Clean chat-owned files immediately after deleting the chat record;
            # permanent Knowledge cleanup must not prevent this cleanup.
            result["attachment_cleanup"] = delete_chat_attachment_data(chat_id)
            result["knowledge_cleanup"] = _knowledge_service(request.app).store.delete_chat_data(chat_id)
            return result
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
    finally:
        generation_lock.release()

@router.post("/api/folders")
def create_folder(request: Request, body: FolderCreateRequest) -> dict[str, Any]:
    """Create a folder at the root or inside another folder."""
    session_store = _session_store(request.app)
    try:
        folder = session_store.create_folder(body.name, parent_id=body.parent_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"folder": folder}

@router.patch("/api/folders/{folder_id}")
def rename_folder(request: Request, folder_id: str, body: FolderRenameRequest) -> dict[str, Any]:
    """Rename a folder while keeping its chats in place."""
    session_store = _session_store(request.app)
    try:
        folder = session_store.rename_folder(folder_id, body.name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"folder": folder}

@router.delete("/api/folders/{folder_id}")
def delete_folder(folder_id: str, request: Request) -> dict[str, Any]:
    """Delete a folder and all nested folders/conversations."""
    session_store = _session_store(request.app)
    if not generation_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Stop generation before deleting a folder.")
    try:
        try:
            result = session_store.delete_folder(folder_id)
            deleted_chat_ids = result.get("deleted_chat_ids", [])
            _discard_session_system_prompts(request.app, deleted_chat_ids)
            result["attachment_cleanup"] = {
                chat_id: delete_chat_attachment_data(chat_id)
                for chat_id in deleted_chat_ids
            }
            _knowledge_service(request.app).store.delete_topic_retrieval_contexts(
                result.get("deleted_folder_ids", [folder_id])
            )
            result["knowledge_cleanup"] = {
                chat_id: _knowledge_service(request.app).store.delete_chat_data(chat_id)
                for chat_id in deleted_chat_ids
            }
            return result
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
    finally:
        generation_lock.release()

@router.post("/api/library/transfer")
def transfer_library_item(body: LibraryTransferRequest, request: Request) -> dict[str, Any]:
    """Move/copy a chat or folder and preserve knowledge state on copies."""
    session_store = _session_store(request.app)
    acquired = False
    if body.copy_item:
        acquired = generation_lock.acquire(blocking=False)
        if not acquired:
            raise HTTPException(status_code=409, detail="Stop generation before copying chats or folders.")
    try:
        try:
            # Materialize the source retrieval contexts before a move/copy
            # changes folder ownership or clones the legacy compatibility rows.
            # This also repairs snapshots for inactive chats in an older topic.
            knowledge = getattr(request.app.state, "knowledge", None)
            if knowledge is not None:
                get_chat_settings = getattr(knowledge, "get_chat_settings", None)
                if not callable(get_chat_settings):
                    get_chat_settings = getattr(
                        getattr(knowledge, "store", None), "get_chat_settings", None
                    )
                source_chat_ids: list[str] = []
                if body.kind == "chat":
                    get_metadata = getattr(session_store, "get_chat_metadata", None)
                    metadata = get_metadata(body.item_id) if callable(get_metadata) else None
                    if metadata is not None:
                        source_chat_ids = [body.item_id]
                elif body.copy_item:
                    library_tree = session_store.list_library()

                    def collect_folder_chat_ids(folder: dict[str, Any]) -> list[str]:
                        chat_ids = [
                            str(chat.get("id")) for chat in folder.get("chats", [])
                            if isinstance(chat, dict) and chat.get("id")
                        ]
                        for child in folder.get("children", []):
                            if isinstance(child, dict):
                                chat_ids.extend(collect_folder_chat_ids(child))
                        return chat_ids

                    def locate_source_folder(folders: list[dict[str, Any]]) -> list[str] | None:
                        for folder in folders:
                            if not isinstance(folder, dict):
                                continue
                            if str(folder.get("id")) == body.item_id:
                                return collect_folder_chat_ids(folder)
                            nested = locate_source_folder(folder.get("children", []))
                            if nested is not None:
                                return nested
                        return None

                    source_chat_ids = locate_source_folder(library_tree.get("folders", [])) or []

                if callable(get_chat_settings):
                    try:
                        for source_chat_id in source_chat_ids:
                            get_chat_settings(source_chat_id)
                    except Exception as exc:
                        raise HTTPException(
                            status_code=503,
                            detail=(
                                "Could not synchronize the source retrieval context before "
                                f"moving or copying: {type(exc).__name__}: {exc}"
                            ),
                        ) from exc

            if body.kind == "chat":
                result = session_store.transfer_chat(
                    body.item_id,
                    target_folder_id=body.target_folder_id,
                    copy=body.copy_item,
                )
            else:
                result = session_store.transfer_folder(
                    body.item_id,
                    target_parent_id=body.target_folder_id,
                    copy=body.copy_item,
                )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if body.copy_item:
            chat_id_map = result.pop("chat_id_map", {})
            if chat_id_map:
                knowledge = _knowledge_service(request.app)
                try:
                    for source_chat_id, copied_chat_id in chat_id_map.items():
                        retrieval_id_map = knowledge.store.copy_chat_knowledge(
                            source_chat_id, copied_chat_id
                        )
                        session_store.remap_retrieval_ids(copied_chat_id, retrieval_id_map)
                        copy_chat_attachment_data(source_chat_id, copied_chat_id)
                except Exception as exc:
                    # Avoid leaving a copied chat/folder with only some of its
                    # knowledge state cloned if the metadata transaction fails.
                    for copied_chat_id in chat_id_map.values():
                        delete_chat_attachment_data(copied_chat_id)
                        knowledge.store.delete_chat_data(copied_chat_id)
                    if body.kind == "folder":
                        try:
                            session_store.delete_folder(result["item"]["id"])
                        except KeyError:
                            pass
                    else:
                        try:
                            session_store.delete_chat(next(iter(chat_id_map.values())))
                        except KeyError:
                            pass
                    raise HTTPException(
                        status_code=500,
                        detail=f"Could not copy chat knowledge settings: {type(exc).__name__}: {exc}",
                    ) from exc
        return result
    finally:
        if acquired:
            generation_lock.release()

@router.get("/api/history")
def history(request: Request, session_id: str = "default") -> dict[str, Any]:
    """Return visible conversation turns so a refreshed page can be restored."""
    session_store = _session_store(request.app)
    session = session_store.get(session_id)
    with session.lock:
        visible_messages = []
        visible_index = 0
        for message in session.messages[1:]:
            if message.get("role") not in {"user", "assistant"}:
                continue
            visible_messages.append({
                "index": visible_index,
                "role": message["role"],
                "content": message.get("content", ""),
                "thinking": message.get("thinking", "") if message["role"] == "assistant" else "",
                "plagiarism_findings": (
                    _add_legacy_plagiarism_phrase_highlights(
                        message.get("plagiarism_findings")
                    ) if message["role"] == "assistant" else None
                ),
                "sources": message.get("sources", []) if message["role"] == "assistant" else [],
                "source_info": message.get("source_info") if message["role"] == "assistant" else None,
                "retrieval_id": message.get("retrieval_id") if message["role"] == "assistant" else None,
                "stats": message.get("stats") if message["role"] == "assistant" else None,
            })
            visible_index += 1
        thinking_enabled = session.thinking_enabled
    return {
        "messages": visible_messages,
        "thinking_enabled": thinking_enabled,
    }

@router.post("/api/messages/edit")
def edit_message(request: Request, body: MessageMutationRequest) -> dict[str, Any]:
    """Edit one message without deleting later messages."""
    session_store = _session_store(request.app)
    if body.content is None:
        raise HTTPException(status_code=400, detail="Replacement content is required.")
    if not generation_lock.acquire(blocking=False):
        raise HTTPException(
            status_code=409,
            detail="Stop the current generation before editing conversation history.",
        )
    try:
        session = session_store.get(body.session_id)
        with session.lock:
            storage_index = _message_storage_index(session, body.index)
            target = session.messages[storage_index]
            if target.get("role") == "user":
                turn_id = target.get("turn_id")
                target.pop("retrieved_passages", None)
                target.pop("retrieval_id", None)
                target.pop("knowledge_search_performed", None)
                _clear_turn_retrieval_metadata(session.messages, turn_id)
            target["content"] = body.content
            if target.get("role") == "assistant":
                # Editing the final answer invalidates the reasoning text that
                # was generated for the original answer.
                target.pop("thinking", None)
            session.invalidate_context_usage()
        session_store.save_session(body.session_id)
        return {
            "updated": True,
            "index": body.index,
            "role": session.messages[storage_index]["role"],
            "content": body.content,
        }
    finally:
        generation_lock.release()

@router.post("/api/messages/delete")
def delete_message(request: Request, body: MessageMutationRequest) -> dict[str, Any]:
    """Delete exactly one selected message, leaving adjacent turns untouched."""
    session_store = _session_store(request.app)
    if not generation_lock.acquire(blocking=False):
        raise HTTPException(
            status_code=409,
            detail="Stop the current generation before editing conversation history.",
        )
    try:
        session = session_store.get(body.session_id)
        with session.lock:
            storage_index = _message_storage_index(session, body.index)
            deleted_message = session.messages[storage_index]
            deleted_role = deleted_message["role"]
            if deleted_role == "user":
                _clear_turn_retrieval_metadata(session.messages, deleted_message.get("turn_id"))
            del session.messages[storage_index]
            session.invalidate_context_usage()
        session_store.save_session(body.session_id)
        return {
            "deleted": True,
            "index": body.index,
            "role": deleted_role,
            "message_count": len(session.messages) - 1,
        }
    finally:
        generation_lock.release()
