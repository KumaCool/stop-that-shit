"""Stop That Shit Hermes Agent native plugin.

Policy remains in the self-contained Node runtime. The Python adapter keeps
Telegram control input separate from the prompt Hermes prepares for the model.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import time
from pathlib import Path
from threading import Lock
from typing import Any, NamedTuple

_PLUGIN_ROOT = Path(__file__).resolve().parent
_RUNTIME = _PLUGIN_ROOT / "runtime" / "stop-that-shit.cjs"
_TIMEOUT_SECONDS = 2.0
_TELEGRAM_TTL_SECONDS = 120.0
_TELEGRAM_CLOCK_SKEW_SECONDS = 5.0
_TELEGRAM_MAX_UPDATES = 512
_TELEGRAM_NON_DIRECT_ENTITIES = {"blockquote", "expandable_blockquote", "code", "pre"}


class _TelegramObservation(NamedTuple):
    update_id: int
    message: Any
    adapter: Any
    bot: Any


def _telegram_message_key(bot: Any, message: Any) -> tuple[int, int, int] | None:
    try:
        chat_id, message_id = message.chat.id, message.message_id
    except AttributeError:
        return None
    if type(chat_id) is int and chat_id != 0 and type(message_id) is int and message_id > 0:
        return id(bot), chat_id, message_id
    return None


def _is_direct_telegram_text(message: Any) -> bool:
    try:
        sender, text, entities = message.from_user, message.text, message.entities or ()
        date = message.date
        return (
            str(message.chat.type) in {"group", "supergroup", "private"}
            and sender is not None and sender.is_bot is False and type(sender.id) is int and sender.id > 0
            and isinstance(text, str) and 0 < len(text) <= 4096
            and message.effective_attachment is None
            and not any(getattr(message, name, None) for name in (
                "sender_chat", "via_bot", "edit_date", "forward_origin", "is_automatic_forward",
                "quote", "external_reply", "reply_to_message",
            ))
            and not any(str(e.type).split(".")[-1].lower() in _TELEGRAM_NON_DIRECT_ENTITIES for e in entities)
            and -_TELEGRAM_CLOCK_SKEW_SECONDS <= time.time() - date.timestamp() < _TELEGRAM_TTL_SECONDS
        )
    except (AttributeError, TypeError, ValueError, OverflowError, OSError):
        return False


class _TelegramObservations:
    """Bounded, one-shot native Telegram observations. They never grant admission."""

    def __init__(self) -> None:
        self.lock = Lock()
        self.updates = {}
        self.messages = {}
        self.overflow_until = 0.0

    def _expire(self, now: float) -> None:
        self.updates = {key: value for key, value in self.updates.items() if value[0] > now}
        self.messages = {key: value for key, value in self.messages.items() if value[0] > now}
        if now >= self.overflow_until:
            self.overflow_until = 0.0

    def expire(self) -> None:
        with self.lock:
            self._expire(time.monotonic())

    def observe(self, update: Any, bot: Any, adapter: Any) -> bool:
        try:
            update_id = update.update_id
            message = update.message
            if message is None:
                message = update.edited_message
            if message is None:
                return False
        except AttributeError:
            return False
        if type(update_id) is not int or update_id < 0:
            return False
        message_key = _telegram_message_key(bot, message)
        if message_key is None:
            return False
        update_key = (id(bot), update_id)
        now = time.monotonic()
        deadline = now + _TELEGRAM_TTL_SECONDS + _TELEGRAM_CLOCK_SKEW_SECONDS
        with self.lock:
            self._expire(now)
            if now < self.overflow_until or len(self.updates) >= _TELEGRAM_MAX_UPDATES:
                self.overflow_until = deadline
                self.updates.clear()
                self.messages.clear()
                return False
            prior = self.updates.get(update_key)
            if prior is not None and prior[1] is not None:
                self.messages[prior[1]] = (deadline, None, prior[2])
            self.updates[update_key] = (deadline, message_key, bot)
            if message_key is not None:
                direct = (prior is None and message_key not in self.messages
                          and update.message is message and _is_direct_telegram_text(message))
                observation = _TelegramObservation(update_id, message, adapter, bot) if direct else None
                self.messages[message_key] = (deadline, observation, bot)
        return True

    def claim(self, raw: Any, update_id: Any) -> _TelegramObservation | None:
        try:
            bot = raw.get_bot()
        except (AttributeError, RuntimeError):
            return None
        key = _telegram_message_key(bot, raw)
        with self.lock:
            deadline, observation, retained_bot = self.messages.get(key, (0.0, None, None))
            if (observation is None or retained_bot is not bot or observation.message is not raw
                    or observation.update_id != update_id):
                return None
            self.messages[key] = (deadline, None, retained_bot)
            if time.monotonic() >= deadline or not _is_direct_telegram_text(raw):
                return None
            return observation


_TELEGRAM = _TelegramObservations()


def _register_telegram(application: Any, adapter: Any) -> None:
    from telegram import Update
    from telegram.ext import TypeHandler

    async def observe(update: Any, context: Any) -> None:
        if _TELEGRAM.observe(update, context.bot, adapter):
            asyncio.get_running_loop().call_later(_TELEGRAM_TTL_SECONDS + _TELEGRAM_CLOCK_SKEW_SECONDS,
                                                  _TELEGRAM.expire)

    # Observe before the core Telegram handler without shadowing any handler.
    group = min(application.handlers, default=0) - 1
    application.add_handler(TypeHandler(Update, observe), group=group)


def _bound_session_value(context: Any, field: str) -> str | None:
    read = getattr(context, "_bound_session_value", None)
    value = read("HERMES_SESSION_" + field) if callable(read) else None
    return value if isinstance(value, str) else None


def _telegram_control_text(context: Any, kwargs: dict[str, Any]) -> str:
    from dataclasses import replace
    from telegram import Message
    from gateway.session import build_session_key
    from plugins.platforms.telegram.telegram_context import group_trigger_text
    from plugins.platforms.telegram.telegram_entities import expand_link_entities

    bound = lambda field: _bound_session_value(context, field)
    session_id, route, chat, thread, actor, chat_type = (
        bound(field) for field in ("ID", "KEY", "CHAT_ID", "THREAD_ID", "ACTOR_ID", "CHAT_TYPE")
    )
    if not session_id or session_id != kwargs.get("session_id") or not (route and chat and actor) or thread is None:
        return ""
    history = kwargs.get("conversation_history")
    row = history[-1] if isinstance(history, (tuple, list)) and history else None
    if not isinstance(row, dict) or row.get("role") != "user":
        return ""

    current = getattr(context, "_SESSION_TURN_EVENT", None)
    event = current.get() if current is not None else None
    if (event is None or event.internal or not event.allow_gateway_control or event.edit_revision
            or event.message_type.value != "text" or event.media_urls):
        return ""
    raw, source = event.raw_message, event.source
    if (not isinstance(raw, Message) or source is None or source.platform.value != "telegram"
            or (source.chat_id, source.thread_id or "", event.sender_id(), source.chat_type)
            != (chat, thread, actor, chat_type)
            or row.get("platform_message_id") != str(raw.message_id)
            or event.message_id != str(raw.message_id) or source.message_id != str(raw.message_id)
            or chat != str(raw.chat.id) or raw.from_user is None or actor != str(raw.from_user.id)
            or type(event.platform_update_id) is not int):
        return ""

    observation = _TELEGRAM.claim(raw, event.platform_update_id)
    if observation is None:
        return ""
    adapter = observation.adapter
    if adapter._effective_message_thread_id(raw) != (thread or None):
        return ""
    observed_group = (
        adapter._telegram_observe_unmentioned_group_messages() and adapter._is_group_chat(raw)
        and chat in adapter._telegram_observe_allowed_chats()
    )
    if observed_group and (not source.shared_session or source.user_id is not None):
        return ""
    extra = adapter.config.extra or {}
    expected_route = build_session_key(
        source, group_sessions_per_user=extra.get("group_sessions_per_user", True),
        thread_sessions_per_user=extra.get("thread_sessions_per_user", False),
        profile=adapter._session_key_profile(source),
    )
    if route != expected_route:
        return ""
    # The prompt remains untouched. This normalized comparison detects text
    # batch merges/rewrites; it never discovers the source or strips a prefix.
    expected_text = group_trigger_text(adapter, raw, expand_link_entities(raw))
    if observed_group:
        # Reproduce the host's attribution for comparison only, using the already
        # matched SDK sender. Never extract a directive from attributed text.
        native_source = replace(source, user_id=actor, user_name=raw.from_user.full_name)
        expected_text = adapter._telegram_group_observe_attributed_text(
            replace(event, source=native_source, text=expected_text)
        )
    return raw.text if event.text == expected_text else ""


def _prompt_text(kwargs: dict[str, Any]) -> Any:
    platform = kwargs.get("platform")
    if platform is not None and str(platform).lower() != "telegram":
        return kwargs.get("user_message", "")
    try:
        from gateway import session_context
    except ImportError:
        session_context = None
    bound_platform = _bound_session_value(session_context, "PLATFORM")
    telegram = any(str(value).lower() == "telegram" for value in (platform, bound_platform))
    if not telegram and os.environ.get("HERMES_SESSION_PLATFORM", "").lower() != "telegram":
        return kwargs.get("user_message", "")
    if platform != "telegram" or bound_platform != "telegram" or session_context is None:
        return ""
    try:
        return _telegram_control_text(session_context, kwargs)
    except Exception:
        return ""


def _hermes_home() -> str:
    return os.environ.get("HERMES_HOME") or str(Path.home() / ".hermes")


def _invoke(envelope: dict[str, Any]) -> dict[str, Any] | None:
    """Run the bundled runtime and return its structured response, fail-open."""
    try:
        completed = subprocess.run(
            ["node", str(_RUNTIME)],
            input=json.dumps(envelope) + "\n",
            text=True,
            capture_output=True,
            timeout=_TIMEOUT_SECONDS,
            cwd=str(_PLUGIN_ROOT),
            env={**os.environ, "HERMES_HOME": _hermes_home()},
            check=False,
        )
        if completed.returncode != 0 or not completed.stdout.strip():
            return None
        result = json.loads(completed.stdout)
        return result if isinstance(result, dict) else None
    except (OSError, subprocess.SubprocessError, ValueError, TypeError):
        return None


def _prompt(**kwargs: Any) -> dict[str, Any] | None:
    result = _invoke({
        "hook_event_name": "pre_llm_call",
        "session_id": kwargs.get("session_id", ""),
        "model": kwargs.get("model"),
        "extra": {
            "user_message": _prompt_text(kwargs),
            "turn_id": kwargs.get("turn_id"),
            "model": kwargs.get("model"),
        },
    })
    return result if result and result.get("context") else None


def _tool(**kwargs: Any) -> dict[str, Any] | None:
    result = _invoke({
        "hook_event_name": "pre_tool_call",
        "session_id": kwargs.get("session_id", ""),
        "tool_call_id": kwargs.get("tool_call_id"),
        "tool_name": kwargs.get("tool_name"),
        "tool_input": kwargs.get("args") or {},
        "cwd": kwargs.get("cwd"),
        "extra": {
            "tool_call_id": kwargs.get("tool_call_id"),
            "turn_id": kwargs.get("turn_id"),
            "user_message": kwargs.get("user_message", ""),
            "async_launched": kwargs.get("async_launched", kwargs.get("asyncLaunched")),
            "run_in_background": kwargs.get("run_in_background", kwargs.get("runInBackground")),
        },
    })
    return result if result and result.get("action") == "block" else None


def _post_tool(**kwargs: Any) -> None:
    if kwargs.get("tool_name") != "delegate_task":
        return
    _invoke({
        "hook_event_name": "post_tool_call",
        "session_id": kwargs.get("session_id", ""),
        "tool_call_id": kwargs.get("tool_call_id"),
        "tool_name": kwargs.get("tool_name"),
        "tool_input": kwargs.get("args") or {},
        "cwd": kwargs.get("cwd"),
        "extra": {
            "tool_call_id": kwargs.get("tool_call_id"),
            "turn_id": kwargs.get("turn_id"),
            "task_id": kwargs.get("task_id"),
            "result": kwargs.get("result"),
            "duration_ms": kwargs.get("duration_ms"),
            "status": kwargs.get("status"),
            "error_type": kwargs.get("error_type"),
            "error_message": kwargs.get("error_message"),
            "async_launched": kwargs.get("async_launched", kwargs.get("asyncLaunched")),
            "run_in_background": kwargs.get("run_in_background", kwargs.get("runInBackground")),
        },
    })


def _subagent_start(**kwargs: Any) -> None:
    _invoke({
        "hook_event_name": "subagent_start",
        "session_id": kwargs.get("parent_session_id") or kwargs.get("session_id", ""),
        "extra": {
            "parent_session_id": kwargs.get("parent_session_id"),
            "parent_turn_id": kwargs.get("parent_turn_id"),
            "parent_subagent_id": kwargs.get("parent_subagent_id"),
            "child_session_id": kwargs.get("child_session_id"),
            "child_subagent_id": kwargs.get("child_subagent_id"),
            "child_role": kwargs.get("child_role"),
            "child_goal": kwargs.get("child_goal"),
            "reservation_id": kwargs.get("reservation_id"),
        },
    })


def _subagent_stop(**kwargs: Any) -> None:
    _invoke({
        "hook_event_name": "subagent_stop",
        "session_id": kwargs.get("parent_session_id") or kwargs.get("session_id", ""),
        "extra": {
            "parent_session_id": kwargs.get("parent_session_id"),
            "parent_turn_id": kwargs.get("parent_turn_id"),
            "child_session_id": kwargs.get("child_session_id"),
            "child_subagent_id": kwargs.get("child_subagent_id"),
            "child_role": kwargs.get("child_role"),
            "child_summary": kwargs.get("child_summary"),
            "child_status": kwargs.get("child_status"),
            "duration_ms": kwargs.get("duration_ms"),
        },
    })


def _session_end(**kwargs: Any) -> None:
    _invoke({
        "hook_event_name": "on_session_end",
        "session_id": kwargs.get("session_id", ""),
        "extra": {
            "completed": kwargs.get("completed"),
            "interrupted": kwargs.get("interrupted"),
            "model": kwargs.get("model"),
            "platform": kwargs.get("platform"),
        },
    })


def register(ctx) -> None:
    """Register the Hermes policy and lifecycle hooks."""
    ctx.register_hook("pre_llm_call", _prompt)
    ctx.register_hook("pre_tool_call", _tool)
    ctx.register_hook("post_tool_call", _post_tool)
    ctx.register_hook("subagent_start", _subagent_start)
    ctx.register_hook("subagent_stop", _subagent_stop)
    ctx.register_hook("on_session_end", _session_end)
    register_platform_handler = getattr(ctx, "register_platform_handler", None)
    if callable(register_platform_handler):
        register_platform_handler("telegram", _register_telegram)
