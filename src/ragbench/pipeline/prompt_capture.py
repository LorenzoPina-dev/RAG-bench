"""Capture the exact prompt payloads observed at the LLM callback boundary."""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from llama_index.core.callbacks.base_handler import BaseCallbackHandler
from llama_index.core.callbacks.schema import CBEventType, EventPayload


def _jsonable(value: Any) -> Any:
    """Convert callback values to stable JSON-safe data without losing text."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Enum):
        return _jsonable(value.value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    for method_name in ("model_dump", "dict", "to_dict"):
        method = getattr(value, method_name, None)
        if callable(method):
            try:
                return _jsonable(method())
            except Exception:
                pass
    return repr(value)


def _message_record(message: Any) -> dict[str, Any]:
    role = getattr(message, "role", None)
    role = getattr(role, "value", role)
    content = getattr(message, "content", None)
    if isinstance(message, dict):
        role = message.get("role", role)
        content = message.get("content", content)
    return {
        "role": str(role or "unknown"),
        "content": _jsonable(content),
    }


class PromptCaptureHandler(BaseCallbackHandler):
    """Thread-safe capture of LlamaIndex's formatted prompt/messages payload.

    No prompt is reconstructed from templates. A record is emitted only when
    the LLM callback actually exposes a formatted prompt or chat messages.
    """

    def __init__(self) -> None:
        super().__init__(event_starts_to_ignore=[], event_ends_to_ignore=[])
        self._lock = threading.RLock()
        self._active = False
        self._events: list[dict[str, Any]] = []
        self._event_index: dict[str, int] = {}

    def start_capture(self) -> None:
        with self._lock:
            self._events = []
            self._event_index = {}
            self._active = True

    def stop_capture(self) -> list[dict[str, Any]]:
        with self._lock:
            self._active = False
            return [_jsonable(item) for item in self._events]

    def on_event_start(
        self,
        event_type: CBEventType,
        payload: Optional[Dict[str, Any]] = None,
        event_id: str = "",
        parent_id: str = "",
        **kwargs: Any,
    ) -> str:
        if event_type != CBEventType.LLM or not payload:
            return event_id
        prompt = payload.get(EventPayload.PROMPT, payload.get("formatted_prompt"))
        messages = payload.get(EventPayload.MESSAGES, payload.get("messages"))
        if prompt is None and messages is None:
            return event_id

        prompt_text = (
            prompt if isinstance(prompt, str)
            else (str(prompt) if prompt is not None else None)
        )
        message_rows = (
            [_message_record(message) for message in messages]
            if isinstance(messages, (list, tuple))
            else []
        )
        record = {
            "event_id": str(event_id),
            "parent_event_id": str(parent_id),
            "captured_at": datetime.now(timezone.utc).isoformat(),
            "prompt_text": prompt_text,
            "messages": message_rows,
            "template": _jsonable(payload.get(EventPayload.TEMPLATE)),
            "template_vars": _jsonable(payload.get(EventPayload.TEMPLATE_VARS)),
            "model_name": _jsonable(payload.get(EventPayload.MODEL_NAME)),
            "capture_source": (
                "llama_index.formatted_prompt"
                if prompt_text is not None
                else "llama_index.chat_messages"
            ),
        }
        with self._lock:
            if self._active and str(event_id) not in self._event_index:
                self._event_index[str(event_id)] = len(self._events)
                self._events.append(record)
        return event_id

    def on_event_end(
        self,
        event_type: CBEventType,
        payload: Optional[Dict[str, Any]] = None,
        event_id: str = "",
        **kwargs: Any,
    ) -> None:
        if event_type != CBEventType.LLM or not payload:
            return
        with self._lock:
            if not self._active:
                return
            index = self._event_index.get(str(event_id))
            if index is None:
                return
            response = payload.get(EventPayload.COMPLETION)
            if response is None:
                response = payload.get(EventPayload.RESPONSE)
            if response is not None:
                self._events[index]["llm_response"] = _jsonable(response)

    def start_trace(self, trace_id: Optional[str] = None) -> None:
        return None

    def end_trace(
        self,
        trace_id: Optional[str] = None,
        trace_map: Optional[Dict[str, List[str]]] = None,
    ) -> None:
        return None


__all__ = ["PromptCaptureHandler"]
