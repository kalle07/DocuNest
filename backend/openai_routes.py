"""OpenAI-compatible chat and text completion API routes."""
from __future__ import annotations

import hmac
import inspect
import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Iterator

from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .api_models.openai import OpenAIChatCompletionRequest, OpenAICompletionRequest
from .chat.tokenization import (
    build_reasoning_options, count_chat_prompt_tokens, count_tokens, fit_generation_tokens,
)
from .chat.formatting import (
    content_to_text, response_mapping, strip_stream_markers, strip_think_markers,
)
from .config import (
    ENABLE_THINKING, MAX_TOKENS, FREQUENCY_PENALTY, MIN_P, PRESENCE_PENALTY,
    REPEAT_PENALTY, TEMPERATURE, TOP_K, TOP_P,
)
from .model_runtime import (
    generation_lock, _current_context_size, _ensure_generation_runtime,
    acquire_chat_generation,
)
from .chat.tool_calls import parse_qwen_tool_calls
from .settings_routes import _apply_system_prompt

router = APIRouter()

def _is_native_context_limit_error(exc: BaseException) -> bool:
    """Recognize llama.cpp context-window failures without guessing token counts."""
    message = str(exc).casefold()
    return any(
        marker in message
        for marker in (
            "context length",
            "context window",
            "n_ctx",
            "prompt is too long",
            "input is too long",
            "exceeds the context",
            "context size exceeded",
        )
    )



def _openai_error(
    message: str,
    *,
    status_code: int = 400,
    error_type: str = "invalid_request_error",
    code: str | None = None,
) -> JSONResponse:
    """Build an OpenAI-style error object instead of FastAPI's detail wrapper."""
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "message": message,
                "type": error_type,
                "param": None,
                "code": code,
            }
        },
    )



def _authorize_openai_request(request: Request) -> JSONResponse | None:
    """Optionally enforce a bearer key; loopback remains the default boundary."""
    configured_key = os.environ.get("OPENAI_API_KEY", "").strip()
    client_host = request.client.host if request.client else ""
    is_loopback = client_host in {"127.0.0.1", "::1", "localhost", "testclient"}

    if configured_key:
        authorization = request.headers.get("authorization", "")
        scheme, _, token = authorization.partition(" ")
        if (
            scheme.lower() != "bearer"
            or not token
            or not hmac.compare_digest(token, configured_key)
        ):
            return _openai_error(
                "A valid Bearer API key is required.",
                status_code=401,
                error_type="authentication_error",
                code="invalid_api_key",
            )
    elif not is_loopback:
        return _openai_error(
            "The OpenAI-compatible API is restricted to localhost unless "
            "OPENAI_API_KEY is configured.",
            status_code=403,
            error_type="authentication_error",
            code="local_only",
        )
    return None



def _json_compatible(value: Any) -> Any:
    """Recursively convert llama.cpp/Pydantic response values to JSON values."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_compatible(item) for item in value]
    mapped = response_mapping(value)
    if mapped:
        return _json_compatible(mapped)
    return str(value)



def _openai_model_id(application: FastAPI) -> str:
    """Return the loaded GGUF filename as the discoverable API model ID."""
    model_path = getattr(application.state, "model_path", None)
    return Path(model_path).name if model_path else "local-model"



def _openai_model_or_error(application: FastAPI) -> tuple[Any | None, JSONResponse | None]:
    """Return the shared loaded model or an OpenAI-compatible 503 response."""
    model = getattr(application.state, "model", None)
    status = getattr(application.state, "load_status", "unloaded")
    if model is not None and status == "ready":
        return model, None
    if status == "error":
        message = getattr(application.state, "load_error", None) or "Model loading failed."
    else:
        message = f"No model is ready (model status: {status}). Load a GGUF in the browser first."
    return None, _openai_error(
        message,
        status_code=503,
        error_type="server_error",
        code="model_not_ready",
    )



def _normalize_openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Validate message roles and normalize text content for llama.cpp chat."""
    normalized: list[dict[str, Any]] = []
    allowed_roles = {"system", "developer", "user", "assistant", "tool"}
    for index, raw in enumerate(messages):
        role = raw.get("role")
        if role not in allowed_roles:
            raise ValueError(
                f"messages[{index}].role must be one of: "
                "system, developer, user, assistant, tool."
            )
        item = dict(raw)
        if role == "developer":
            item["role"] = "system"
        content = item.get("content")
        if isinstance(content, list):
            text_parts: list[str] = []
            for part in content:
                if not isinstance(part, dict):
                    continue
                part_type = part.get("type")
                if part_type in {"text", "input_text"}:
                    value = part.get("text")
                    if isinstance(value, str):
                        text_parts.append(value)
                elif part_type in {"image_url", "input_image"}:
                    raise ValueError(
                        "Image input is not enabled in this model server. "
                        "Use text-only messages until a vision encoder is configured."
                    )
            item["content"] = "".join(text_parts)
        elif content is not None and not isinstance(content, str):
            raise ValueError(f"messages[{index}].content must be text or text parts.")
        normalized.append(item)
    return normalized



def _acquire_openai_generation(
    application: FastAPI,
) -> tuple[Any | None, threading.Event | None, JSONResponse | None]:
    """Reload the remembered chat model if needed, then reserve generation."""
    try:
        generation_acquired = acquire_chat_generation(application)
    except Exception as exc:
        return None, None, _openai_error(
            f"Could not reload the last selected chat model: {type(exc).__name__}: {exc}",
            status_code=503,
            error_type="server_error",
            code="model_not_ready",
        )
    if not generation_acquired:
        return None, None, _openai_error(
            "Another generation or model operation is already running.",
            status_code=409,
            error_type="server_error",
            code="model_busy",
        )
    model, error = _openai_model_or_error(application)
    if error is not None:
        generation_lock.release()
        return None, None, error

    cancel_event = _ensure_generation_runtime(application)
    with application.state.generation_state_lock:
        cancel_event.clear()
        application.state.generation_active = True
        application.state.generation_phase = "generation"
    return model, cancel_event, None



def _finish_openai_generation(
    application: FastAPI,
    cancel_event: threading.Event,
) -> None:
    """Release the shared generation state and operation lock exactly once."""
    with application.state.generation_state_lock:
        application.state.generation_active = False
        application.state.generation_phase = "idle"
        cancel_event.clear()
    generation_lock.release()



def _openai_usage(
    model: Any,
    messages: list[dict[str, Any]],
    completion_text: str,
    native_usage: dict[str, Any] | None = None,
    *,
    prompt_tokens_exact: int | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | dict[str, Any] | None = None,
    parallel_tool_calls: bool | None = None,
    reasoning_prefix: str | None = None,
) -> dict[str, int] | None:
    """Return exact/native usage; omit it when tool prompt usage is unavailable."""
    native_usage = native_usage or {}
    try:
        prompt_tokens = int(native_usage.get("prompt_tokens"))
    except (TypeError, ValueError):
        prompt_tokens = 0
    try:
        completion_tokens = int(native_usage.get("completion_tokens"))
    except (TypeError, ValueError):
        completion_tokens = 0

    if prompt_tokens <= 0:
        if prompt_tokens_exact is not None:
            prompt_tokens = int(prompt_tokens_exact)
        elif tools or any(
            message.get("tool_calls") or message.get("function_call")
            for message in messages
        ):
            # The native C chat-template API does not expose OpenAI tool-schema
            # rendering. Do not invent a prompt-usage number for these requests.
            return None
        else:
            prompt_tokens = count_chat_prompt_tokens(
                model,
                messages,
                tools=tools,
                tool_choice=tool_choice,
                parallel_tool_calls=parallel_tool_calls,
                reasoning_prefix=reasoning_prefix,
            )
    if completion_tokens <= 0 and completion_text:
        completion_tokens = count_tokens(model, completion_text, add_bos=False)

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }



def _openai_chat_kwargs(
    body: OpenAIChatCompletionRequest,
    application: FastAPI,
) -> dict[str, Any]:
    """Translate standard OpenAI generation parameters to llama.cpp kwargs."""
    context_parameters = getattr(application.state, "chat_template_parameters", set())
    thinking = ENABLE_THINKING if body.thinking is None else body.thinking
    options: dict[str, Any] = {
        "messages": _normalize_openai_messages(body.messages),
        "temperature": TEMPERATURE if body.temperature is None else body.temperature,
        "top_p": TOP_P if body.top_p is None else body.top_p,
        "top_k": TOP_K if body.top_k is None else body.top_k,
        "min_p": MIN_P if body.min_p is None else body.min_p,
        "max_tokens": (
            body.max_completion_tokens
            if body.max_completion_tokens is not None
            else body.max_tokens if body.max_tokens is not None else MAX_TOKENS
        ),
        "repeat_penalty": REPEAT_PENALTY if body.repeat_penalty is None else body.repeat_penalty,
        "frequency_penalty": (
            FREQUENCY_PENALTY
            if body.frequency_penalty is None else body.frequency_penalty
        ),
        "presence_penalty": (
            PRESENCE_PENALTY
            if body.presence_penalty is None else body.presence_penalty
        ),
        "stream": body.stream,
    }
    optional = {
        "stop": body.stop,
        "seed": body.seed,
        "response_format": body.response_format,
        "logit_bias": body.logit_bias,
        "tools": body.tools,
        "tool_choice": body.tool_choice,
        "parallel_tool_calls": body.parallel_tool_calls,
    }
    for name, value in optional.items():
        if value is not None and name in context_parameters:
            options[name] = value
    options.update(build_reasoning_options(context_parameters, bool(thinking)))
    return options



def _openai_chunk(
    completion_id: str,
    created: int,
    model_id: str,
    delta: dict[str, Any],
    finish_reason: str | None = None,
) -> dict[str, Any]:
    """Create one OpenAI chat-completion stream chunk."""
    return {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_id,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish_reason,
        }],
    }



def _stream_openai_chat(
    *,
    response: Any,
    model: Any,
    application: FastAPI,
    cancel_event: threading.Event,
    messages: list[dict[str, Any]],
    model_id: str,
    max_tokens: int,
    include_usage: bool,
    prompt_tokens_exact: int,
    tool_definitions: list[dict[str, Any]] | None = None,
    tool_choice: str | dict[str, Any] | None = None,
    parallel_tool_calls: bool | None = None,
) -> Iterator[str]:
    """Adapt llama.cpp stream events to OpenAI chat.completion.chunk SSE."""
    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    generated: list[str] = []
    native_usage: dict[str, Any] = {}
    marker_carry = ""
    in_think = False
    role_sent = False
    native_tool_calls_seen = False
    buffer_tool_text = bool(tool_definitions) and tool_choice != "none"
    finish_reason = "stop"
    iterator = iter(response) if not isinstance(response, dict) else iter([response])

    def emit(payload: dict[str, Any]) -> str:
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    try:
        for raw_chunk in iterator:
            if cancel_event.is_set():
                break
            chunk = response_mapping(raw_chunk)
            if not chunk:
                continue
            usage_value = response_mapping(chunk.get("usage"))
            if usage_value:
                native_usage.update(usage_value)

            for raw_choice in chunk.get("choices") or []:
                choice = response_mapping(raw_choice)
                delta = response_mapping(choice.get("delta"))
                if not delta:
                    message = response_mapping(choice.get("message"))
                    if message:
                        delta = message
                outgoing: dict[str, Any] = {}
                if not role_sent:
                    outgoing["role"] = "assistant"
                    role_sent = True
                text_piece = content_to_text(delta.get("content"))
                if text_piece:
                    visible, marker_carry, in_think = strip_stream_markers(
                        marker_carry + text_piece,
                        in_think=in_think,
                    )
                    if visible:
                        generated.append(visible)
                        if not buffer_tool_text:
                            outgoing["content"] = visible
                for key in ("tool_calls", "function_call", "refusal"):
                    if key in delta:
                        if key == "tool_calls" and delta[key]:
                            native_tool_calls_seen = True
                        outgoing[key] = _json_compatible(delta[key])
                if outgoing:
                    yield emit(_openai_chunk(
                        completion_id, created, model_id, outgoing
                    ))
                if choice.get("finish_reason"):
                    finish_reason = str(choice["finish_reason"])

        if marker_carry:
            trailing, _, _ = strip_stream_markers(
                marker_carry,
                final=True,
                in_think=in_think,
            )
            if trailing:
                generated.append(trailing)
                if not buffer_tool_text:
                    yield emit(_openai_chunk(
                        completion_id, created, model_id, {"content": trailing}
                    ))

        if buffer_tool_text:
            buffered_content = "".join(generated)
            if not native_tool_calls_seen:
                cleaned_content, parsed_tool_calls = parse_qwen_tool_calls(
                    buffered_content, tool_definitions, tool_choice,
                    parallel_tool_calls,
                )
            else:
                cleaned_content, parsed_tool_calls = buffered_content, []

            if cleaned_content:
                yield emit(_openai_chunk(
                    completion_id, created, model_id, {"content": cleaned_content}
                ))
            if parsed_tool_calls:
                stream_calls = [
                    {
                        "index": index,
                        "id": call["id"],
                        "type": "function",
                        "function": call["function"],
                    }
                    for index, call in enumerate(parsed_tool_calls)
                ]
                yield emit(_openai_chunk(
                    completion_id, created, model_id,
                    {"tool_calls": stream_calls},
                ))
                finish_reason = "tool_calls"
            elif native_tool_calls_seen:
                finish_reason = "tool_calls"

        if cancel_event.is_set():
            finish_reason = "stop"
        elif not native_usage and len(generated) and finish_reason != "tool_calls":
            completion_count = int(
                native_usage.get("completion_tokens")
                or count_tokens(model, "".join(generated), add_bos=False)
            )
            if completion_count >= max_tokens:
                finish_reason = "length"

        yield emit(_openai_chunk(
            completion_id, created, model_id, {}, finish_reason
        ))
        if include_usage:
            usage = _openai_usage(
                model, messages, "".join(generated), native_usage,
                prompt_tokens_exact=prompt_tokens_exact,
                tools=tool_definitions,
                tool_choice=tool_choice,
                parallel_tool_calls=parallel_tool_calls,
            )
            if usage is not None:
                yield emit({
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [],
                    "usage": usage,
                })
        yield "data: [DONE]\n\n"
    except GeneratorExit:
        cancel_event.set()
        close = getattr(response, "close", None)
        if callable(close):
            close()
        raise
    except Exception as exc:
        context_error = _is_native_context_limit_error(exc)
        error = {
            "error": {
                "message": str(exc),
                "type": "context_length_exceeded" if context_error else "server_error",
                "param": None,
                "code": "context_length_exceeded" if context_error else "generation_error",
            }
        }
        yield emit(error)
        yield "data: [DONE]\n\n"
    finally:
        close = getattr(response, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass
        _finish_openai_generation(application, cancel_event)



@router.get("/v1/models", tags=["OpenAI-compatible API"])
def openai_list_models(request: Request) -> JSONResponse:
    """List the one model currently loaded by the browser application."""
    auth_error = _authorize_openai_request(request)
    if auth_error is not None:
        return auth_error
    model, model_error = _openai_model_or_error(request.app)
    if model_error is not None:
        return JSONResponse(content={"object": "list", "data": []})
    model_path = getattr(request.app.state, "model_path", None)
    model_id = _openai_model_id(request.app)
    try:
        created = int(Path(model_path).stat().st_mtime) if model_path else int(time.time())
    except OSError:
        created = int(time.time())
    return JSONResponse(content={
        "object": "list",
        "data": [{
            "id": model_id,
            "object": "model",
            "created": created,
            "owned_by": "local",
        }],
    })



@router.get("/v1/models/{model_id:path}", tags=["OpenAI-compatible API"])
def openai_retrieve_model(model_id: str, request: Request) -> JSONResponse:
    """Return details for the currently loaded single-model backend."""
    auth_error = _authorize_openai_request(request)
    if auth_error is not None:
        return auth_error
    _model, model_error = _openai_model_or_error(request.app)
    if model_error is not None:
        return model_error
    loaded_id = _openai_model_id(request.app)
    requested_id = model_id.strip()
    if requested_id not in {loaded_id, getattr(request.app.state, "model_path", None)}:
        # A single-model OpenAI-compatible backend accepts caller aliases. It
        # cannot switch GGUFs; the active GGUF remains the sole served model.
        requested_id = loaded_id
    model_path = getattr(request.app.state, "model_path", None)
    try:
        created = int(Path(model_path).stat().st_mtime) if model_path else int(time.time())
    except OSError:
        created = int(time.time())
    return JSONResponse(content={
        "id": requested_id,
        "object": "model",
        "created": created,
        "owned_by": "local",
    })



@router.post("/v1/chat/completions", tags=["OpenAI-compatible API"])
def openai_chat_completions(
    body: OpenAIChatCompletionRequest,
    request: Request,
):
    """Generate OpenAI-compatible chat completions with the shared GGUF model."""
    auth_error = _authorize_openai_request(request)
    if auth_error is not None:
        return auth_error
    try:
        messages = _normalize_openai_messages(body.messages)
    except ValueError as exc:
        return _openai_error(str(exc), status_code=400)
    if not messages:
        return _openai_error("messages must contain at least one message.")

    application = request.app
    if body.tools and "tools" not in getattr(
        application.state, "chat_template_parameters", set()
    ):
        return _openai_error(
            "The loaded llama-cpp-python binding does not expose native tool definitions; "
            "tool calls cannot be requested reliably with this runtime.",
            status_code=501,
            error_type="server_error",
            code="tool_calling_unsupported",
        )
    unsupported_knowledge_fields = {
        "knowledge", "use_knowledge", "library_id", "topic_ids",
        "document_ids", "knowledge_use_reranker", "knowledge_candidate_count",
        "knowledge_result_count", "knowledge_queries",
    }
    supplied_extensions = set((getattr(body, "model_extra", None) or {}).keys())
    unsupported = sorted(supplied_extensions & unsupported_knowledge_fields)
    if unsupported:
        return _openai_error(
            "Knowledge retrieval and generated retrieval queries are browser-chat features. "
            "The external OpenAI-compatible API accepts conversation messages only.",
            status_code=400,
            error_type="invalid_request_error",
            code="knowledge_not_available_on_external_api",
        )

    # The external API is a normal multi-turn endpoint. Preserve all caller
    # messages exactly; only apply the explicitly supplied legacy prompt field.
    if body.system_prompt is not None:
        messages = _apply_system_prompt(messages, body.system_prompt)
    model, cancel_event, error = _acquire_openai_generation(application)
    if error is not None:
        return error
    assert cancel_event is not None
    try:
        context_size = _current_context_size(application)
        supported_parameters = getattr(
            application.state, "chat_template_parameters", set()
        )
        thinking_enabled = ENABLE_THINKING if body.thinking is None else body.thinking
        reasoning_options = build_reasoning_options(
            supported_parameters, bool(thinking_enabled)
        )
        reasoning_prefix = (
            str(reasoning_options.get("reasoning_start"))
            if reasoning_options.get("reasoning_start_in_prompt")
            else None
        )
        requested_max_tokens = int(
            body.max_completion_tokens
            if body.max_completion_tokens is not None
            else body.max_tokens if body.max_tokens is not None else MAX_TOKENS
        )
        uses_native_tool_prompt = bool(body.tools) or any(
            message.get("tool_calls") or message.get("function_call")
            for message in messages
        )
        if uses_native_tool_prompt:
            # OpenAI tool schemas/tool-call messages are formatted internally
            # by llama-cpp-python's chat handler. The low-level C template API
            # does not accept those fields, so do not substitute a different
            # prompt or an approximate count. Let llama.cpp enforce n_ctx.
            prompt_tokens_exact = None
            effective_max_tokens = requested_max_tokens
        else:
            prompt_tokens_exact = count_chat_prompt_tokens(
                model,
                messages,
                reasoning_prefix=reasoning_prefix,
            )
            effective_max_tokens = fit_generation_tokens(
                context_size, prompt_tokens_exact, requested_max_tokens
            )
        model_id = body.model or _openai_model_id(application)
        kwargs = _openai_chat_kwargs(body, application)
        kwargs["messages"] = messages
        kwargs["max_tokens"] = effective_max_tokens
        include_usage = bool((body.stream_options or {}).get("include_usage", False))
        if body.stream and "stream_options" in getattr(
            application.state, "chat_template_parameters", set()
        ):
            # Request native usage internally even when the client does not ask
            # to receive a usage chunk. This also counts hidden reasoning tokens.
            kwargs["stream_options"] = {"include_usage": True}
        with application.state.generation_state_lock:
            application.state.generation_phase = "generation"
        response = model.create_chat_completion(**kwargs)
    except ValueError as exc:
        _finish_openai_generation(application, cancel_event)
        return _openai_error(
            str(exc), status_code=413, error_type="context_length_exceeded",
            code="context_length_exceeded",
        )
    except Exception as exc:
        _finish_openai_generation(application, cancel_event)
        if _is_native_context_limit_error(exc):
            return _openai_error(
                f"llama.cpp rejected the request because it exceeds the model context: {exc}",
                status_code=413,
                error_type="context_length_exceeded",
                code="context_length_exceeded",
            )
        return _openai_error(
            f"Could not prepare or generate the completion: {type(exc).__name__}: {exc}",
            status_code=500, error_type="server_error", code="generation_error",
        )

    if body.stream:
        return StreamingResponse(
            _stream_openai_chat(
                response=response,
                model=model,
                application=application,
                cancel_event=cancel_event,
                messages=messages,
                model_id=model_id,
                max_tokens=effective_max_tokens,
                include_usage=include_usage,
                prompt_tokens_exact=prompt_tokens_exact,
                tool_definitions=body.tools,
                tool_choice=body.tool_choice,
                parallel_tool_calls=body.parallel_tool_calls,
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    try:
        result = response_mapping(response)
        choices = result.get("choices") or []
        if not choices:
            raise RuntimeError("The model returned no completion choices.")
        choice = response_mapping(choices[0])
        message = response_mapping(choice.get("message"))
        content = strip_think_markers(content_to_text(message.get("content")))
        output_message = _json_compatible(message)
        output_message["role"] = "assistant"
        native_tool_calls = output_message.get("tool_calls")
        if body.tools and not native_tool_calls:
            content, parsed_tool_calls = parse_qwen_tool_calls(
                content, body.tools, body.tool_choice, body.parallel_tool_calls
            )
            if parsed_tool_calls:
                output_message["tool_calls"] = parsed_tool_calls
        else:
            parsed_tool_calls = []
        output_message["content"] = (
            content if content else None if output_message.get("tool_calls") else ""
        )
        usage = _openai_usage(
            model, messages, content_to_text(message.get("content")),
            response_mapping(result.get("usage")),
            prompt_tokens_exact=prompt_tokens_exact,
            tools=body.tools,
            tool_choice=body.tool_choice,
            parallel_tool_calls=body.parallel_tool_calls,
            reasoning_prefix=reasoning_prefix,
        )
        payload = {
            "id": result.get("id") or f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": result.get("created") or int(time.time()),
            "model": model_id,
            "choices": [{
                "index": 0,
                "message": output_message,
                "finish_reason": (
                    "tool_calls"
                    if output_message.get("tool_calls")
                    else choice.get("finish_reason") or "stop"
                ),
            }],
        }
        if usage is not None:
            payload["usage"] = usage
        return JSONResponse(content=_json_compatible(payload))
    except Exception as exc:
        return _openai_error(
            f"Model response could not be formatted: {type(exc).__name__}: {exc}",
            status_code=500,
            error_type="server_error",
            code="response_format_error",
        )
    finally:
        _finish_openai_generation(application, cancel_event)



@router.post("/v1/completions", tags=["OpenAI-compatible API"])
def openai_text_completions(
    body: OpenAICompletionRequest,
    request: Request,
):
    """Serve the legacy OpenAI text-completions endpoint for plain prompts."""
    auth_error = _authorize_openai_request(request)
    if auth_error is not None:
        return auth_error
    if isinstance(body.prompt, list):
        if len(body.prompt) != 1:
            return _openai_error("This single-model endpoint accepts one prompt at a time.")
        prompt = body.prompt[0]
    else:
        prompt = body.prompt
    if not prompt:
        return _openai_error("prompt cannot be empty.")

    application = request.app
    model, cancel_event, error = _acquire_openai_generation(application)
    if error is not None:
        return error
    assert cancel_event is not None
    model_id = body.model or _openai_model_id(application)
    try:
        context_size = _current_context_size(application)
        prompt_tokens_exact = count_tokens(model, prompt, add_bos=True)
        effective_max_tokens = fit_generation_tokens(
            context_size, prompt_tokens_exact, body.max_tokens
        )
        completion_parameters = set(inspect.signature(model.create_completion).parameters)
    except ValueError as exc:
        _finish_openai_generation(application, cancel_event)
        return _openai_error(
            str(exc), status_code=413, error_type="context_length_exceeded",
            code="context_length_exceeded",
        )
    except (TypeError, RuntimeError) as exc:
        _finish_openai_generation(application, cancel_event)
        return _openai_error(
            f"Could not count the completion prompt: {exc}", status_code=500,
            error_type="server_error", code="token_count_error",
        )
    kwargs: dict[str, Any] = {
        "prompt": prompt,
        "max_tokens": effective_max_tokens,
        "temperature": (
            TEMPERATURE if body.temperature is None else body.temperature
        ),
        "top_p": TOP_P if body.top_p is None else body.top_p,
        "top_k": TOP_K if body.top_k is None else body.top_k,
        "min_p": MIN_P if body.min_p is None else body.min_p,
        "repeat_penalty": (
            REPEAT_PENALTY
            if body.repeat_penalty is None else body.repeat_penalty
        ),
        "presence_penalty": (
            PRESENCE_PENALTY
            if body.presence_penalty is None else body.presence_penalty
        ),
        "frequency_penalty": (
            FREQUENCY_PENALTY
            if body.frequency_penalty is None else body.frequency_penalty
        ),
        "stream": body.stream,
    }
    if body.stop is not None:
        kwargs["stop"] = body.stop
    if body.seed is not None and "seed" in completion_parameters:
        kwargs["seed"] = body.seed
    if body.suffix is not None:
        if "suffix" not in completion_parameters:
            _finish_openai_generation(application, cancel_event)
            return _openai_error(
                "The installed llama-cpp-python binding does not support completion suffixes.",
                status_code=400,
                code="unsupported_parameter",
            )
        kwargs["suffix"] = body.suffix

    try:
        response = model.create_completion(**kwargs)
    except Exception as exc:
        _finish_openai_generation(application, cancel_event)
        return _openai_error(
            f"Model generation failed: {type(exc).__name__}: {exc}",
            status_code=500,
            error_type="server_error",
            code="generation_error",
        )

    if body.stream:
        def completion_stream() -> Iterator[str]:
            completion_id = f"cmpl-{uuid.uuid4().hex}"
            created = int(time.time())
            generated: list[str] = []
            iterator = iter(response) if not isinstance(response, dict) else iter([response])
            try:
                for raw_chunk in iterator:
                    if cancel_event.is_set():
                        break
                    chunk = response_mapping(raw_chunk)
                    for raw_choice in chunk.get("choices") or []:
                        choice = response_mapping(raw_choice)
                        piece = choice.get("text")
                        if isinstance(piece, str) and piece:
                            generated.append(piece)
                            payload = {
                                "id": completion_id,
                                "object": "text_completion",
                                "created": created,
                                "model": model_id,
                                "choices": [{
                                    "text": piece,
                                    "index": 0,
                                    "finish_reason": None,
                                }],
                            }
                            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                usage = _openai_usage(
                    model, [{"role": "user", "content": prompt}], "".join(generated),
                    prompt_tokens_exact=prompt_tokens_exact,
                )
                reason = (
                    "stop"
                    if cancel_event.is_set()
                    else "length"
                    if usage["completion_tokens"] >= effective_max_tokens
                    else "stop"
                )
                final_payload = {
                    "id": completion_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_id,
                    "choices": [{
                        "text": "",
                        "index": 0,
                        "finish_reason": reason,
                    }],
                }
                yield (
                    f"data: {json.dumps(final_payload, ensure_ascii=False)}\n\n"
                )
                yield "data: [DONE]\n\n"
            except GeneratorExit:
                cancel_event.set()
                close = getattr(response, "close", None)
                if callable(close):
                    close()
                raise
            except Exception as exc:
                error_payload = {
                    "error": {
                        "message": str(exc),
                        "type": "server_error",
                        "param": None,
                        "code": "generation_error",
                    }
                }
                yield f"data: {json.dumps(error_payload, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"
            finally:
                close = getattr(response, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass
                _finish_openai_generation(application, cancel_event)

        return StreamingResponse(
            completion_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    try:
        result = response_mapping(response)
        choices = result.get("choices") or []
        if not choices:
            raise RuntimeError("The model returned no completion choices.")
        choice = response_mapping(choices[0])
        text = choice.get("text", "")
        if not isinstance(text, str):
            text = ""
        usage = _openai_usage(
            model,
            [{"role": "user", "content": prompt}],
            text,
            response_mapping(result.get("usage")),
            prompt_tokens_exact=prompt_tokens_exact,
        )
        return JSONResponse(content=_json_compatible({
            "id": result.get("id") or f"cmpl-{uuid.uuid4().hex}",
            "object": "text_completion",
            "created": result.get("created") or int(time.time()),
            "model": model_id,
            "choices": [{
                "text": text,
                "index": 0,
                "finish_reason": choice.get("finish_reason") or "stop",
            }],
            "usage": usage,
        }))
    except Exception as exc:
        return _openai_error(
            f"Model response could not be formatted: {type(exc).__name__}: {exc}",
            status_code=500,
            error_type="server_error",
            code="response_format_error",
        )
    finally:
        _finish_openai_generation(application, cancel_event)
