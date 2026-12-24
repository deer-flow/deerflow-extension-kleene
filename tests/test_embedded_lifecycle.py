"""Failure semantics of one-shot observation, separate from the Gateway's task lifecycle."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest
from deerflow import client, config, extensions
from deerflow.extensions import ExtensionSpec
from kleene import KleeneVerifier, ModelPhysicalRecord, ObservedMessage, content_sha256, read_jsonl
from kleene.deerflow import chat_once, stream_once

from deerflow_extension_kleene import embedded


@pytest.fixture
def configured(monkeypatch, tmp_path):
    spec = ExtensionSpec(
        use="deerflow_extension_kleene:install", config={"trace_path": str(tmp_path), "report_language": "en"}
    )
    app = SimpleNamespace(plugins=[ExtensionSpec(use="no_such_module:install", required=True), spec])
    monkeypatch.setattr(config, "get_app_config", lambda: app)
    monkeypatch.setattr(extensions, "_loaded", extensions.EMPTY_EXTENSIONS)
    return app


def record(run_id="r"):
    loaded = extensions.get_agent_build_extensions()
    [(_, collector)] = loaded.task_lifecycle
    run = collector.for_request(
        SimpleNamespace(runtime=SimpleNamespace(context={"run_id": run_id, "thread_id": "thread"})),
        frozenset({"model_physical", "tool_raw", "tool_visible"}),
    )
    run.bundle.model_physical.append(
        ModelPhysicalRecord(run_id, "lead", 1, 1, (ObservedMessage(0, "human", content_sha256("private-input")),))
    )


def clean():
    assert extensions.get_loaded_extensions() is extensions.EMPTY_EXTENSIONS
    assert extensions.get_agent_build_extensions() is extensions.EMPTY_EXTENSIONS


@pytest.mark.parametrize("case", ["missing", "duplicate", "outer", "inner", "unset", "invalid", "no_dir"])
def test_reject_bad_preflight_before_any_business_call(case, configured, monkeypatch, tmp_path):
    spec = configured.plugins[-1]
    if case == "missing":
        configured.plugins.pop()
    elif case == "duplicate":
        configured.plugins.append(spec)
    elif case == "outer":
        spec.enabled = False
    elif case == "inner":
        spec.config["enabled"] = "off"
    elif case == "unset":
        spec.config.clear()
    elif case == "invalid":
        spec.config["report_language"] = "private-value"
    elif case == "no_dir":
        item = tmp_path / "existing.txt"
        item.write_text("old")
        spec.config["trace_path"] = str(item / "events")
    monkeypatch.setattr(client, "DeerFlowClient", lambda **k: pytest.fail("unexpected client"))
    with pytest.raises(RuntimeError) as failure:
        chat_once("private-prompt")
    assert "private" not in str(failure.value)
    clean()


def test_no_config_switch_or_registry_replacement(configured):
    with pytest.raises(RuntimeError, match="DEER_FLOW_CONFIG_PATH"):
        chat_once("ask", config_path="other.yaml")
    registered = extensions.ExtensionRegistry().build()
    with extensions.bind_agent_build_extensions(registered):
        with pytest.raises(RuntimeError):
            chat_once("ask")
        assert extensions.get_agent_build_extensions() is registered
    clean()


@pytest.mark.parametrize("api", ["chat", "stream"])
@pytest.mark.parametrize("last", ["error", "ok"])
def test_only_final_host_marked_fallback_is_inconclusive(configured, tmp_path, monkeypatch, api, last):
    class Client:
        def chat(self, message, **kwargs):
            list(self.stream(message, **kwargs))
            return "unchanged"

        def stream(self, *args, **kwargs):
            record()
            for key, flag in [("error", True), (last, False)]:
                yield SimpleNamespace(
                    type="messages-tuple",
                    data={
                        "type": "ai",
                        "content": "private error-looking text",
                        "id": key,
                        "additional_kwargs": {"deerflow_error_fallback": flag},
                    },
                )
            yield SimpleNamespace(type="end")

    monkeypatch.setattr(client, "DeerFlowClient", Client)
    if api == "chat":
        assert chat_once("ask") == "unchanged"
    else:
        assert len(list(stream_once("ask"))) == 3
    [p] = tmp_path.glob("*.jsonl")
    report = KleeneVerifier().verify(read_jsonl(p))
    assert report.verdict == ("UNKNOWN" if last == "error" else "PASS")
    assert ("EMBEDDED_FALLBACK" in {f.code for f in report.findings}) == (last == "error")
    assert "private error-looking text" not in p.read_text("utf8") + p.with_suffix(".report.txt").read_text("utf8")
    clean()


def test_terminal_worker_restores_registry_even_on_interrupt(configured, monkeypatch):
    import deerflow.tui.cli as cli

    def interrupt(argv):
        assert extensions.get_loaded_extensions().has_middleware_contributors
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "main", interrupt)
    with pytest.raises(KeyboardInterrupt):
        embedded._worker(["--tui"])
    clean()


def test_stream_yields_outside_binding_and_releases_on_close(configured, monkeypatch, tmp_path):
    final = []

    class Client:
        def stream(self, *a, **kw):
            try:
                record()
                yield SimpleNamespace(type="values")
                yield SimpleNamespace(type="end")
            finally:
                final.append(extensions.get_agent_build_extensions())

    monkeypatch.setattr(client, "DeerFlowClient", Client)
    with closing(stream_once("ask")) as events:
        assert next(events).type == "values"
        clean()
    assert len(final) == 1 and final[0] is not extensions.EMPTY_EXTENSIONS
    clean()
    [path] = tmp_path.glob("*.jsonl")
    assert not path.with_suffix(".report.txt").exists()
    assert KleeneVerifier().verify(read_jsonl(path)).verdict == "UNKNOWN"


@pytest.mark.parametrize("events", [["values"], ["values", "end", "error"]])
def test_stream_without_clean_end_never_certifies_prefix(configured, monkeypatch, tmp_path, events):
    def stream(*a, **kw):
        record()
        for event in events:
            yield SimpleNamespace(type=event)

    monkeypatch.setattr(client, "DeerFlowClient", type("Client", (), {"stream": staticmethod(stream)}))
    assert [ev.type for ev in stream_once("ask")] == events
    [path] = tmp_path.glob("*.jsonl")
    assert KleeneVerifier().verify(read_jsonl(path)).verdict == "UNKNOWN"
    assert not path.with_suffix(".report.txt").exists()
    clean()


def test_concurrent_turns_are_isolated_and_old_files_untouched(configured, tmp_path, monkeypatch):
    from threading import Barrier

    old = tmp_path / "run.jsonl"
    old.write_text("old")
    configured.plugins[-1].config["trace_path"] = str(old)
    barrier = Barrier(2, timeout=10)

    class Client:
        def chat(self, message, thread_id):
            list(self.stream(message))
            return message

        def stream(self, message):
            record(message)
            barrier.wait()
            yield SimpleNamespace(type="end")

    monkeypatch.setattr(client, "DeerFlowClient", Client)
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(chat_once, ["a", "b"])) == ["a", "b"]
    assert old.read_text() == "old"
    fresh = list(tmp_path.glob("run-*.jsonl"))
    assert len(fresh) == 2
    assert {read_jsonl(p).model_physical[0].run_id for p in fresh} == {"a", "b"}
    assert len(list(tmp_path.glob("*.report.txt"))) == 2
    clean()


def test_io_failure_never_masks_a_response_or_an_exception(configured, tmp_path, monkeypatch, capsys):
    calls = []
    original = ValueError("host failure")

    def chat(message, thread_id):
        calls.append(message)
        record()
        if message == "b":
            raise original
        return message

    def broken(bundle, target):
        Path(target).write_text("partial")
        raise OSError("private-failure")

    monkeypatch.setattr(client, "DeerFlowClient", type("Client", (), {"chat": staticmethod(chat)}))
    monkeypatch.setattr(embedded, "write_jsonl", broken)
    assert chat_once("a") == "a"
    with pytest.raises(ValueError) as exc:
        chat_once("b")
    assert exc.value is original
    assert calls == ["a", "b"] and not list(tmp_path.iterdir())
    assert "private-failure" not in capsys.readouterr().err
    clean()
