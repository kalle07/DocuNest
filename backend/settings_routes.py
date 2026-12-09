"""System prompt, thinking and chat settings routes."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, FastAPI, HTTPException, Request

from .api_models.chat import SystemPromptRequest
from .api_models.session import ThinkRequest, SessionRequest
from .chat.templates import build_effective_system_prompt
from .model_runtime import _runtime_system_prompt_lock as _system_prompt_lock
from .session import get_session_store as _session_store

router = APIRouter()


def _apply_system_prompt(messages: list[dict[str, Any]], system_prompt: str) -> list[dict[str, Any]]:
    """Prepend the configured prompt while preserving a caller's system message."""
    prompt = system_prompt.strip()
    if not prompt:
        return messages
    for item in messages:
        if item.get("role") == "system":
            existing = str(item.get("content") or "").strip()
            item["content"] = f"{prompt}\n\n{existing}" if existing else prompt
            return messages
    messages.insert(0, {"role": "system", "content": prompt})
    return messages



@router.post("/api/think")
def set_thinking(body: ThinkRequest, request: Request) -> dict[str, Any]:
    """Set /think mode for one browser session."""
    session = _session_store(request.app).get(body.session_id)
    with session.lock:
        session.set_thinking(body.enabled)
    _session_store(request.app).save_session(body.session_id)
    return {"thinking_enabled": session.thinking_enabled}



def _chat_includes_documents(application: FastAPI, session_id: str) -> bool:
    """Read the active chat's document-inclusion setting for prompt preview/editing."""
    knowledge_service = getattr(application.state, "knowledge", None)
    knowledge_store = getattr(knowledge_service, "store", None)
    get_chat_settings = getattr(knowledge_service, "get_chat_settings", None)
    if not callable(get_chat_settings):
        get_chat_settings = getattr(knowledge_store, "get_chat_settings", None)
    if not callable(get_chat_settings):
        return False
    try:
        settings = get_chat_settings(session_id)
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                "Could not read this chat's document-inclusion setting: "
                f"{type(exc).__name__}: {exc}"
            ),
        ) from exc
    return bool(settings.get("enabled"))



def _discard_session_system_prompts(application: FastAPI, session_ids: list[str]) -> None:
    """Release session prompt overrides when chats are permanently deleted."""
    with _system_prompt_lock(application):
        prompt_sessions = getattr(application.state, "system_prompt_sessions", {})
        for session_id in session_ids:
            prompt_sessions.pop(session_id, None)



def _get_session_system_prompt(
    application: FastAPI,
    session_id: str,
    *,
    include_documents: bool | None = None,
) -> tuple[str, bool, str, int]:
    """Return a consistent prompt/template/revision snapshot for one chat."""
    with _system_prompt_lock(application):
        prompt_sessions = getattr(application.state, "system_prompt_sessions", {})
        template_prompt = str(getattr(
            application.state,
            "system_prompt_template",
            getattr(application.state, "system_prompt", ""),
        ))
        revision = int(getattr(application.state, "system_prompt_revision", 0))
        if isinstance(prompt_sessions, dict) and session_id in prompt_sessions:
            # Presence, not truthiness, matters: an intentionally empty prompt is an edit.
            return str(prompt_sessions[session_id]), True, template_prompt, revision
    if include_documents is None:
        include_documents = _chat_includes_documents(application, session_id)
    return (
        build_effective_system_prompt(template_prompt, include_documents),
        False,
        template_prompt,
        revision,
    )



@router.get("/api/settings/system-prompt")
def get_system_prompt(request: Request, session_id: str = "default") -> dict[str, Any]:
    """Return the prompt displayed and used for this chat's current Knowledge mode."""
    include_documents = _chat_includes_documents(request.app, session_id)
    prompt, user_edited, template_prompt, revision = _get_session_system_prompt(
        request.app, session_id, include_documents=include_documents
    )
    return {
        "system_prompt": prompt,
        "base_system_prompt": prompt,
        "template_system_prompt": template_prompt,
        "include_documents": include_documents,
        "user_edited": user_edited,
        "revision": revision,
    }



@router.delete("/api/settings/system-prompt")
def reset_system_prompt(
    request: Request,
    session_id: str = "default",
    model_revision: int | None = None,
) -> dict[str, Any]:
    """Discard one chat's override and restore its model-template prompt."""
    application = request.app
    with _system_prompt_lock(application):
        revision = int(getattr(application.state, "system_prompt_revision", 0))
        if model_revision is not None and model_revision != revision:
            raise HTTPException(
                status_code=409,
                detail="The model changed while the prompt was being reset. Reload the prompt editor.",
            )
        prompt_sessions = getattr(application.state, "system_prompt_sessions", None)
        if isinstance(prompt_sessions, dict):
            prompt_sessions.pop(session_id, None)
    return get_system_prompt(request, session_id)



@router.put("/api/settings/system-prompt")
def update_system_prompt(body: SystemPromptRequest, request: Request) -> dict[str, Any]:
    """Store the exact edited prompt for this chat and this loaded-model session."""
    # Older installations may still have the pre-revision SystemPromptRequest
    # schema loaded (for example, when backend files were updated selectively).
    # Treat a missing field as an unversioned save instead of crashing the ASGI
    # request. Newer clients still get the stale-model protection when supplied.
    requested_model_revision = getattr(body, "model_revision", None)
    with _system_prompt_lock(request.app):
        revision = int(getattr(request.app.state, "system_prompt_revision", 0))
        if requested_model_revision is not None and requested_model_revision != revision:
            raise HTTPException(
                status_code=409,
                detail="The model changed while this prompt was being saved. Reload the prompt editor.",
            )
        prompt_sessions = getattr(request.app.state, "system_prompt_sessions", None)
        if not isinstance(prompt_sessions, dict):
            prompt_sessions = {}
            request.app.state.system_prompt_sessions = prompt_sessions
        prompt_sessions[body.session_id] = body.system_prompt
        template_prompt = str(getattr(request.app.state, "system_prompt_template", ""))
    include_documents = _chat_includes_documents(request.app, body.session_id)
    return {
        "saved": True,
        "system_prompt": body.system_prompt,
        "base_system_prompt": body.system_prompt,
        "template_system_prompt": template_prompt,
        "include_documents": include_documents,
        "user_edited": True,
        "revision": revision,
    }



@router.post("/api/reset")
def reset_session(body: SessionRequest, request: Request) -> dict[str, bool]:
    """Clear the session's conversation but preserve its thinking setting."""
    session = _session_store(request.app).get(body.session_id)
    with session.lock:
        session.reset_messages()
    _session_store(request.app).save_session(body.session_id)
    return {"reset": True}
