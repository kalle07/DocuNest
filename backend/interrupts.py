"""Best-effort native llama.cpp generation interruption support."""

from __future__ import annotations

import ctypes
import importlib
import logging
from typing import Any

LOGGER = logging.getLogger(__name__)


def install_abort_callback(model: Any, cancel_event: Any) -> tuple[object | None, str]:
    """Install llama.cpp's native abort callback when the binding exposes it.

    The callback is retained by the caller for as long as the model is loaded.
    If this llama-cpp-python build does not expose the C API, callers can still
    use cooperative cancellation between streamed tokens.
    """
    context = getattr(model, "_ctx", None)
    if context is None:
        context = getattr(model, "ctx", None)
    if context is None:
        return None, "model context is not exposed by this binding"

    modules: list[Any] = []
    for module_name in ("llama_cpp.llama_cpp", "llama_cpp"):
        try:
            modules.append(importlib.import_module(module_name))
        except ImportError:
            continue

    setter = None
    for module in modules:
        candidate = getattr(module, "llama_set_abort_callback", None)
        if callable(candidate):
            setter = candidate
            break

    low_level = modules[0] if modules else None
    callback_type = None
    for module in modules:
        for name in ("ggml_abort_callback", "llama_abort_callback"):
            candidate = getattr(module, name, None)
            if candidate is not None:
                callback_type = candidate
                break
        if callback_type is not None:
            break

    if callback_type is None and setter is not None:
        argtypes = getattr(setter, "argtypes", None)
        if argtypes and len(argtypes) > 1:
            candidate = argtypes[1]
            if isinstance(candidate, type) and issubclass(candidate, ctypes._CFuncPtr):
                callback_type = candidate

    if callback_type is None:
        callback_type = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p)

    callback = callback_type(lambda _user_data: bool(cancel_event.is_set()))

    if setter is not None:
        try:
            setter(context, callback, None)
            return callback, "native llama_set_abort_callback installed"
        except Exception as exc:
            LOGGER.debug("Python abort callback registration failed: %s", exc)

    # Some builds expose the C symbol in their shared library without exposing
    # a Python wrapper. Bind that symbol using the existing context pointer type.
    shared_library = getattr(low_level, "lib", None) if low_level is not None else None
    if shared_library is None:
        return None, "llama_set_abort_callback is not exported by this binding"

    native_setter = getattr(shared_library, "llama_set_abort_callback", None)
    if native_setter is None:
        return None, "llama_set_abort_callback is not available in the native library"

    try:
        native_setter.argtypes = [type(context), callback_type, ctypes.c_void_p]
        native_setter.restype = None
        native_setter(context, callback, None)
        return callback, "native C abort callback installed"
    except Exception as exc:
        return None, f"native abort callback registration failed: {exc}"
