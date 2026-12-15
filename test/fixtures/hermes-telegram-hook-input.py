"""Inspect #154's hook payload offline with a prepared Hermes Python (-IB)."""

import argparse
import asyncio
from hashlib import sha256
from importlib.metadata import version
from itertools import count
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

DIRECTIVE = "$stop-that-shit change hash=allow"
BODY = DIRECTIVE + "\nFixture task"
GROUP = -1008000000001
FORUM = -1008000000002
OPENER = "Fixture opener"
PACKAGE_NAME = "stop-that-shit"
MESSAGE_DATE = int(time.time())


def read_plugin_state(home, session_id):
    key = sha256(session_id.encode()).hexdigest()[:24]
    file = home / PACKAGE_NAME / "sessions" / f"{key}.json"
    assert file.is_file(), f"packaged plugin did not persist session {session_id}"
    return json.loads(file.read_text(encoding="utf-8"))


async def verify(home):
    from agent.turn_context import _collect_pre_llm_call_context
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.platforms.event import MessageEvent, MessageType
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource
    from hermes_cli import lifecycle

    admissions = []
    turns = []
    has_hook = lifecycle.has_hook
    ainvoke_hook = lifecycle.ainvoke_hook

    async def capture_admission(name, **kwargs):
        if name == "post_gateway_admission":
            admissions.append(kwargs)
        return await ainvoke_hook(name, **kwargs)

    class OfflineRunner(GatewayRunner):
        async def _run_agent(self, *, source, session_id, message, **kwargs):
            agent = SimpleNamespace(session_id=session_id, platform=source.platform.value, model="offline")
            persisted = kwargs.get("persist_user_message")
            with patch("hermes_cli.lifecycle.invoke_hook", return_value=[]) as invoke:
                _collect_pre_llm_call_context(
                    agent, effective_task_id="probe", turn_id="probe-turn",
                    original_user_message=message if persisted is None else persisted,
                    messages=[], conversation_history=[],
                )
            assert invoke.call_args.args == ("pre_llm_call",)
            turns.append(invoke.call_args.kwargs)
            return {"final_response": "ordinary turn", "messages": []}

    runner = OfflineRunner(GatewayConfig(
        sessions_dir=home / "sessions", multiplex_profiles=False,
        group_sessions_per_user=False, thread_sessions_per_user=False,
        platforms={Platform.TELEGRAM: PlatformConfig(enabled=True)},
    ))
    assert runner._session_db_init_error is None, runner._session_db_init_error

    async def send(text, thread, message_id, *, sender="101", entities=(), channel_context=None):
        source = SessionSource(platform=Platform.TELEGRAM, chat_id="-1008000000001",
                               chat_type="group", thread_id=thread, user_id=sender, user_name="Fixture")
        raw = SimpleNamespace(text=text, entities=entities, forward_origin=None)
        with (
            patch.object(lifecycle, "has_hook", side_effect=lambda name: name == "post_gateway_admission" or has_hook(name)),
            patch.object(lifecycle, "ainvoke_hook", side_effect=capture_admission),
        ):
            return await runner._handle_message(MessageEvent(
                text=text, message_type=MessageType.TEXT, source=source, raw_message=raw,
                message_id=message_id, channel_context=channel_context,
            ))

    sessions = []
    routes = []
    for thread in (None, "11"):
        assert await send(DIRECTIVE, thread, "1") == "ordinary turn"
        admitted = admissions[-1]
        assert set(admitted) == {"session_key", "platform", "source", "message_id", "text"}
        assert admitted["platform"] == "telegram"
        assert admitted["source"].get("thread_id") == thread
        assert admitted["message_id"] == "1" and admitted["text"] == DIRECTIVE
        routes.append(admitted["session_key"])
        typed = turns[-1]
        sessions.append(typed["session_id"])
        assert typed["user_message"] == f"[Fixture] {DIRECTIVE}"
        assert await send(DIRECTIVE, thread, "2", entities=(SimpleNamespace(type="blockquote"),)) == "ordinary turn"
        assert admissions[-1] == {**admitted, "message_id": "2"}, "admission exposed quote provenance"
        assert turns[-1] == typed, "hook payload distinguished the native quote from typed text"
        assert await send("ordinary message", thread, "3", channel_context=DIRECTIVE) == "ordinary turn"
        assert admissions[-1] == {**admitted, "message_id": "3", "text": "ordinary message"}
        assert turns[-1]["user_message"] == f"{DIRECTIVE}\n\n[New message]\n[Fixture] ordinary message"
        count = len(turns)
        assert await send(DIRECTIVE, thread, "4", sender="103") is None
        assert len(turns) == count
        assert len(admissions) == count
    assert sessions[0] != sessions[1]
    assert routes[0] != routes[1]
    print("PASS: group and topic have distinct route keys and session IDs")
    print("PASS: typed text and native quote have equal admission payloads except for message_id, and equal prompt payloads")
    print("PASS: backfill appears only in the prompt payload; the unlisted sender reaches neither hook")
    print("post_gateway_admission fields:", ", ".join(sorted(admissions[0])))
    print("pre_llm_call fields:", ", ".join(sorted(turns[0])))


async def verify_native(home, host, *, package=False, observe_groups=False):
    """Observe real hook dispatch on the Telegram adapter -> inference path."""
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.platforms.base import SendResult
    from gateway.run import GatewayRunner
    from hermes_cli.plugins import discover_plugins, iter_hook_callbacks
    from openai.types.chat import ChatCompletion
    from run_agent import AIAgent
    import telegram
    from telegram.ext import ApplicationBuilder

    platform = PlatformConfig(enabled=True, extra={"require_mention": False})
    if observe_groups:
        platform.extra.update(observe_unmentioned_group_messages=True,
                              group_allowed_chats=[str(GROUP)])
    runner = GatewayRunner(GatewayConfig(
        sessions_dir=home / "sessions", multiplex_profiles=False,
        group_sessions_per_user=False, thread_sessions_per_user=False,
        platforms={Platform.TELEGRAM: platform},
    ))
    assert runner._session_db_init_error is None, runner._session_db_init_error
    discover_plugins()
    for name in ("pre_gateway_dispatch", "post_gateway_admission", "pre_llm_call"):
        assert iter_hook_callbacks(name), f"probe plugin did not register {name}"
    # Import the records from the same module instance the host's loader registered.
    hooks = tuple(iter_hook_callbacks("pre_llm_call"))
    records = next(cb.__globals__["records"] for cb in hooks if "records" in cb.__globals__)
    if package:
        expected = home / "plugins" / PACKAGE_NAME / "__init__.py"
        assert any(Path(cb.__globals__["__file__"]).resolve() == expected for cb in hooks), (
            "Hermes did not load the packaged plugin from the fixture profile"
        )

    adapter = runner._create_adapter(Platform.TELEGRAM, platform)
    assert type(adapter).__name__ == "TelegramAdapter", type(adapter)
    modules = [sys.modules[cls.__module__] for cls in (GatewayRunner, type(adapter), AIAgent)]
    for module in modules:
        assert Path(module.__file__).resolve().is_relative_to(host), module.__file__
    print(f"Python: {sys.executable}; Telegram SDK: {version('python-telegram-bot')} at {telegram.__file__}", flush=True)
    print("Host source:", *(module.__file__ for module in modules), sep="\n", flush=True)
    runner.adapters[Platform.TELEGRAM] = adapter
    runner._wire_adapter_handlers(adapter)
    native = ApplicationBuilder().token("1:offline-fixture").build()
    # Skip Bot API initialization, not PTB's handler dispatch.
    native._initialized = True
    dispatch_errors = []

    async def record_dispatch_error(update, context):
        dispatch_errors.append(context.error)

    native.add_error_handler(record_dispatch_error)
    adapter._wire_plugin_handlers(native)
    adapter._register_handlers(native)
    assert native.handlers.get(-99), "probe has no SDK observer"
    assert runner._busy_input_mode == adapter._busy_text_mode == "queue"
    provider = []
    sent = []
    update_ids = count(100)
    loop = asyncio.get_running_loop()
    provider_entered = asyncio.Event()
    release_provider = Event()

    def respond(self, api_kwargs, *args, **kwargs):
        user_text = api_kwargs["messages"][-1]["content"]
        provider.append((self.session_id, user_text))
        if user_text == f"[Fixture] {OPENER}":
            loop.call_soon_threadsafe(provider_entered.set)
            assert release_provider.wait(timeout=30), "test did not release the busy turn"
        return ChatCompletion.model_validate({
            "id": "fixture", "created": 1760000000, "model": "gpt-4o-mini",
            "object": "chat.completion",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "ordinary turn"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
        })

    async def deliver(chat_id, content, *args, **kwargs):
        sent.append((chat_id, content))
        return SendResult(success=True, message_id=str(9000 + len(sent)))

    async def wait_for_turns():
        async with asyncio.timeout(30):
            while tasks := [task for task in adapter._background_tasks if not task.done()]:
                await asyncio.gather(*tasks)

    async def send(message_id, *, chat_id=GROUP, thread=None, sender=101,
                   text=BODY, wait_for_turn=True, **metadata):
        message = {
            "message_id": message_id, "date": MESSAGE_DATE,
            "from": {"id": sender, "first_name": "Fixture", "is_bot": False},
            "chat": {"id": chat_id, "type": "supergroup", "title": "Fixture group"},
            "text": text, **metadata,
        }
        if thread is not None:
            message["chat"]["is_forum"] = True
            message.update(message_thread_id=thread, is_topic_message=True)
        update = telegram.Update.de_json({"update_id": next(update_ids), "message": message}, native.bot)
        await native.process_update(update)
        assert not dispatch_errors, dispatch_errors
        flushes = list(adapter._pending_text_batch_tasks.values())
        if flushes:
            await asyncio.wait_for(asyncio.gather(*flushes), timeout=10)
        if wait_for_turn:
            await wait_for_turns()

    async def queue_followup(topic_key, opener_id, message_id, *, text=BODY, entities=()):
        before = len(provider)
        provider_entered.clear()
        release_provider.clear()
        try:
            await send(opener_id, chat_id=FORUM, thread=11, text=OPENER, wait_for_turn=False)
            await asyncio.wait_for(provider_entered.wait(), timeout=20)
            await send(message_id, chat_id=FORUM, thread=11, text=text, entities=entities,
                       wait_for_turn=False)
            # Wait until the real debounce has enqueued the event. Releasing earlier can
            # leave the buffer for the adapter to dispatch later as a fresh idle turn.
            debounce = adapter._text_debounce_store().get(topic_key)
            if debounce is not None and debounce.task is not None:
                await asyncio.wait_for(asyncio.shield(debounce.task), timeout=10)
            queued = adapter._pending_messages.get(topic_key)
            assert queued is not None and queued.message_id == str(message_id), queued
            assert isinstance(queued.raw_message, telegram.Message)
            assert [str(e.type) for e in queued.raw_message.entities] == [e["type"] for e in entities]
            observed = [row for row in records["native"]
                        if row[:4] == (str(FORUM), "11", "101", str(message_id))]
            assert len(observed) == 1, observed
            assert observed[0][4] >= 100 and observed[0][5] == text, observed
            assert observed[0][6] == tuple(entity["type"] for entity in entities), observed
            assert len(provider) == before + 1, "follow-up ran before the opening turn returned"
        finally:
            release_provider.set()
        await wait_for_turns()
        assert len(provider) == len(records["prompt"]) == before + 2, (provider, records, sent)
        return records["prompt"][-2:]

    with (patch.object(AIAgent, "_interruptible_api_call", respond),
          patch.object(adapter, "send", deliver),
          patch.object(adapter, "_ensure_forum_commands", return_value=None)):
        blockquote = [{"type": "blockquote", "offset": 0, "length": len(DIRECTIVE)}]
        denied_body = BODY.replace("hash=allow", "hash=deny")
        if package:
            await send(1)
            group = records["prompt"][-1]
            expected_group_text = f"[Fixture|101]\n{BODY}" if observe_groups else f"[Fixture] {BODY}"
            assert expected_group_text in provider[-1][1], provider[-1]
            state = lambda: read_plugin_state(home, group[0])["contract"]
            assert (state()["mode"], state()["hashPolicy"]) == ("change", "allow"), (
                f"direct Telegram group control was not applied (observe_groups={observe_groups})"
            )
            for message_id, metadata in (
                (2, {"entities": blockquote}),
                (3, {"forward_origin": {"type": "hidden_user", "date": MESSAGE_DATE,
                                        "sender_user_name": "Original author"}}),
                (4, {"entities": [{"type": "code", "offset": 0, "length": len(DIRECTIVE)}]}),
                (5, {}),
            ):
                text = f"[Fixture] {denied_body}" if message_id == 5 else denied_body
                await send(message_id, text=text, **metadata)
                assert denied_body in provider[-1][1], provider[-1]
                assert state()["hashPolicy"] == "allow", f"group negative update {message_id} changed policy"
            assert state()["hashPolicy"] == "allow"
            await send(1, chat_id=FORUM, thread=11, text="Start the topic fixture")
            topic = records["prompt"][-1]
            assert topic[2] and topic[4][:4] == ("telegram", str(FORUM), "11", "101")
            assert topic[0] != group[0]
            assert read_plugin_state(home, topic[0])["contract"]["mode"] != "change"
            _, followup = await queue_followup(topic[4][4], 5, 6)
            assert followup[0] == topic[0] and followup[3] == "6" and followup[4][-1] == "5"
            contract = read_plugin_state(home, topic[0])["contract"]
            assert contract["mode"] == "change", (
                f"queued directly authored Telegram directive did not set change: {contract}"
            )
            assert contract["hashPolicy"] == "allow", contract
            assert f"[Fixture] {BODY}" in provider[-1][1], provider[-1]
            print("PASS: packaged plugin persisted the queued direct control in the executing topic")
            _, quoted = await queue_followup(topic[4][4], 7, 8, text=denied_body, entities=blockquote)
            assert quoted[0] == topic[0] and quoted[3] == "8" and denied_body in provider[-1][1]
            assert read_plugin_state(home, topic[0])["contract"]["hashPolicy"] == "allow"
            assert state()["hashPolicy"] == "allow"
            print(f"PASS: packaged group direct and group/queued topic negatives (observe_groups={observe_groups})")
            return

        await send(1)
        await send(1, chat_id=FORUM, thread=11)
        await send(2, entities=blockquote)
        await send(3, forward_origin={"type": "hidden_user", "date": MESSAGE_DATE,
                                      "sender_user_name": "Original author"})
        await send(4, sender=103)
        assert len(provider) == len(records["prompt"]) == 4, (provider, records, sent)
        assert [(row[0], row[1], row[3]) for row in records["ingress"]] == [
            (str(GROUP), None, "1"), (str(FORUM), "11", "1"),
            (str(GROUP), None, "2"), (str(GROUP), None, "3"),
        ]
        assert records["ingress"][0][4:] == (BODY, (), False)
        assert records["ingress"][2][4:] == (BODY, ("blockquote",), False)
        assert records["ingress"][3][4:] == (BODY, (), True)
        assert [row[-1] for row in records["admission"]] == ["1", "1", "2", "3"]
        assert records["admission"][0][0] != records["admission"][1][0]
        group, topic, quote, forward = records["prompt"]
        assert group[0] == quote[0] == forward[0] != topic[0]
        assert [row[2] for row in (group, topic, quote, forward)] == [True, True, False, False]
        assert [row[3] for row in (group, topic, quote, forward)] == ["1", "1", "2", "3"]
        assert group[4][:5] == ("telegram", str(GROUP), "", "101", records["admission"][0][0])
        assert topic[4][:5] == ("telegram", str(FORUM), "11", "101", records["admission"][1][0])
        assert all(text == f"[Fixture] {BODY}" for _, text in provider), provider
        assert all(text == f"[Fixture] {BODY}" for *_, text in (group, topic, quote, forward))

        topic_key = topic[4][4]
        direct_pair = await queue_followup(topic_key, 5, 6)
        quoted_pair = await queue_followup(topic_key, 7, 8, text=denied_body, entities=blockquote)

    assert provider == [(row[0], row[-1]) for row in records["prompt"]]
    assert sum(text == "ordinary turn" for _, text in sent) == 8, sent
    assert [row[3] for row in records["ingress"]] == ["1", "1", "2", "3", "5", "7"], records
    assert [row[-1] for row in records["admission"]] == ["1", "1", "2", "3", "5", "7"], records
    assert [(row[0], row[1], row[2], row[3]) for row in records["native"]] == [
        (str(GROUP), None, "101", "1"), (str(FORUM), "11", "101", "1"),
        (str(GROUP), None, "101", "2"), (str(GROUP), None, "101", "3"),
        (str(GROUP), None, "103", "4"), (str(FORUM), "11", "101", "5"),
        (str(FORUM), "11", "101", "6"), (str(FORUM), "11", "101", "7"),
        (str(FORUM), "11", "101", "8"),
    ], records["native"]
    for (opener, followup), opener_id, message_id, text in (
        (direct_pair, "5", "6", BODY), (quoted_pair, "7", "8", denied_body),
    ):
        assert followup[0] == opener[0] == topic[0] and followup[1] != opener[1]
        assert not followup[2] and followup[3] == message_id and followup[-1] == f"[Fixture] {text}"
        assert followup[4] == (*topic[4][:-1], opener_id), followup
        observed = next(row for row in records["native"] if row[3] == message_id)
        assert followup[3] == observed[3]
        assert followup[4][:5] == ("telegram", str(FORUM), "11", "101", topic_key), followup
        assert followup[4][5] == followup[0] == topic[0]

    assert not any(row[3] == "4" for row in records["prompt"]), "native observation is not authorization"
    print("PASS: session/chat/topic distinguish idle messages with the same Telegram message ID")
    print("PASS: quote and forward provenance is visible at ingress, absent from the identical model text; unauthorized sender never appears")
    print("PASS: public Telegram handler observed all updates; message IDs (6, 8) matched their queued turns in chat/topic/sender scope")
    print("PASS: native observation included unauthorized sender 103 without authorizing a turn")
    print("PASS: queued direct (6) and quoted (8) text both ran in the topic; neither ingress nor post-admission observed them")
    print("Queued current row / session message context: 6 / 5 and 8 / 7")



def configure_native_probe(home, *, package=False):
    # This profile is created by the fixture, not the operator's Hermes profile.
    plugins = f"sts-154-probe, {PACKAGE_NAME}" if package else "sts-154-probe"
    (home / "config.yaml").write_text(f"""\
plugins:
  enabled: [{plugins}]
model:
  default: gpt-4o-mini
  provider: custom
  base_url: http://127.0.0.1:1/v1
  api_key: offline-fixture-only
  context_length: 128000
  streaming: false
memory:
  memory_enabled: false
  user_profile_enabled: false
display:
  busy_input_mode: queue
auxiliary:
  title_generation:
    enabled: false
""", encoding="utf-8")
    probe = home / "plugins" / "sts-154-probe"
    probe.mkdir(parents=True)
    if package:
        shutil.copytree(Path(__file__).resolve().parents[2] / ".hermes-plugin",
                        probe.parent / PACKAGE_NAME, ignore=shutil.ignore_patterns("__pycache__"))
    (probe / "plugin.yaml").write_text("name: sts-154-probe\nversion: '1.0'\n", encoding="utf-8")
    (probe / "__init__.py").write_text('''\
from gateway.session_context import get_session_env

records = {"ingress": [], "admission": [], "prompt": [], "native": []}

def ingress(event, **kwargs):
    raw = event.raw_message
    if event.source.platform.value == "telegram":
        records["ingress"].append((event.source.chat_id, event.source.thread_id,
            event.source.user_id, event.message_id, raw.text,
            tuple(str(e.type) for e in raw.entities), raw.forward_origin is not None))

def admission(session_key, source, message_id, **kwargs):
    records["admission"].append((session_key, source.get("chat_id"), source.get("thread_id"),
                                  source.get("user_id"), message_id))

def prompt(session_id, conversation_history, **kwargs):
    row = conversation_history[-1]
    records.setdefault("turn_row", []).append((row.get("platform_message_id"), row.get("content")))
    scope = tuple(get_session_env("HERMES_SESSION_" + key) for key in
                  ("PLATFORM", "CHAT_ID", "THREAD_ID", "ACTOR_ID", "KEY", "ID", "MESSAGE_ID"))
    records["prompt"].append((session_id, kwargs["turn_id"], kwargs["is_first_turn"],
                               row.get("platform_message_id"), scope, kwargs["user_message"]))

def register_native_handlers(native, adapter):
    from telegram import Update
    from telegram.ext import TypeHandler

    async def observe(update, context):
        message = update.effective_message
        if message is None:
            return
        chat = update.effective_chat
        sender = message.from_user
        records["native"].append((
            str(chat.id), str(getattr(message, "message_thread_id", None) or "") or None,
            str(sender.id) if sender is not None else None, str(message.message_id),
            update.update_id, message.text or "",
            tuple(str(entity.type) for entity in (message.entities or ())),
            message.forward_origin is not None,
        ))

    native.add_handler(TypeHandler(Update, observe), group=-99)

def register(ctx):
    ctx.register_hook("pre_gateway_dispatch", ingress)
    ctx.register_hook("post_gateway_admission", admission)
    ctx.register_hook("pre_llm_call", prompt)
    ctx.register_platform_handler("telegram", register_native_handlers)
''', encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path, help="Hermes source directory")
    parser.add_argument("--native", action="store_true", help="replay Telegram SDK updates with the real agent turn")
    parser.add_argument("--package", action="store_true", help="exercise the packaged plugin in the native replay")
    parser.add_argument("--observe-groups", action="store_true", help="exercise observed group attribution")
    args = parser.parse_args()
    if args.package and not args.native:
        parser.error("--package requires --native")
    if args.observe_groups and not args.package:
        parser.error("--observe-groups requires --package")
    host = args.host.resolve(strict=True)
    sys.path.insert(0, str(host))
    with tempfile.TemporaryDirectory(prefix="sts154-gateway-") as directory:
        os.environ.clear()
        os.environ.update(HOME=directory, USERPROFILE=directory, HERMES_HOME=directory,
                          PATH=os.defpath, TMPDIR=directory, HERMES_DISABLE_LAZY_INSTALLS="1",
                          UV_OFFLINE="1", TELEGRAM_ALLOWED_USERS="101",
                          TELEGRAM_GROUP_ALLOWED_USERS="101")
        home = Path(directory)
        copied_plugin = home / "plugins" / PACKAGE_NAME
        runtime_args = ["node", str(copied_plugin / "runtime" / "stop-that-shit.cjs")]

        def offline(event, audit_args):
            if args.package and event == "subprocess.Popen":
                executable, argv, cwd, env = audit_args
                if (executable == "node" and argv == runtime_args and cwd == str(copied_plugin)
                        and env and env.get("HERMES_HOME") == directory):
                    return
            if event in {"socket.connect", "socket.bind", "socket.getaddrinfo", "subprocess.Popen",
                         "os.exec", "os.posix_spawn", "os.system"}:
                raise PermissionError(f"offline fixture refused {event}")

        sys.addaudithook(offline)
        if args.native:
            logging.basicConfig(level=logging.WARNING)
            configure_native_probe(home, package=args.package)
            asyncio.run(verify_native(home, host, package=args.package, observe_groups=args.observe_groups))
        else:
            asyncio.run(verify(home))


if __name__ == "__main__":
    main()
