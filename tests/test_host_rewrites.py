"""A real historical request rewrite needs evidence, not a naked suffix check."""

from dataclasses import replace
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
from deerflow.agents.middlewares.tool_output_budget_middleware import elide_superseded_write_payloads
from kleene import KleeneVerifier, export_repro, read_jsonl
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from deerflow_extension_kleene.adapter import (
    DeerFlowKleeneCollector,
    ModelPhysicalObserverMiddleware,
    ToolRawObserverMiddleware,
    ToolVisibleObserverMiddleware,
)


def collect(path, mode, tamper, retry=False):
    c = DeerFlowKleeneCollector(run_id="unit", trace_path=path)
    raw = ToolRawObserverMiddleware(c)
    visible = ToolVisibleObserverMiddleware(c)
    model = ModelPhysicalObserverMiddleware(c)

    def tool(name, key, args, response):
        tc = {"id": key, "name": name, "args": args}
        req = SimpleNamespace(tool_call=tc)
        msg = ToolMessage(
            content=response,
            tool_call_id=key,
            name=name,
            additional_kwargs={"deerflow_tool_meta": {"status": "success"}},
        )
        result = visible.wrap_tool_call(req, lambda r: raw.wrap_tool_call(r, lambda _: msg))
        return [AIMessage("", tool_calls=[tc]), result]

    if mode == "preview":
        trim_messages_to_budget = pytest.importorskip(
            "deerflow.agents.middlewares.context_window",
            reason="This host has no historical preview middleware",
            exc_type=ModuleNotFoundError,
        ).trim_messages_to_budget
        messages = [
            HumanMessage("before"),
            *tool("read_file", "a", {"path": "/fixture"}, "a" * 1200),
            HumanMessage("now"),
        ]

        def chars(msgs):
            return sum(len(m.content) for m in msgs)

        changed = trim_messages_to_budget(messages, target_tokens=520, token_counter=chars)
        assert len(changed) == len(messages) and len(changed[2].content) < 500
        if tamper:
            msg = changed[2]
            changed[2] = msg.model_copy(update={"content": "b" + msg.content[1:]})
    else:
        messages = [
            *tool("write_file", "a", {"path": "/fixture", "content": "x" * 1800}, "ok"),
            *tool("read_file", "b", {"path": "/fixture"}, "new"),
            HumanMessage("now"),
        ]
        changed = elide_superseded_write_payloads(messages, min_chars=20, keep_recent=0)
        assert len(changed[0].tool_calls[0]["args"]["content"]) < 350
        if tamper:
            call = changed[0].tool_calls[0]
            changed[0] = AIMessage("", tool_calls=[{**call, "args": {**call["args"], "path": "/another"}}])
    if retry:
        model.wrap_model_call(SimpleNamespace(messages=messages), lambda _: None)
    model.wrap_model_call(SimpleNamespace(messages=changed), lambda _: None)
    report = c.verify()
    assert KleeneVerifier().verify(read_jsonl(path)) == report
    if retry:
        bundle = read_jsonl(path)
        bundle.model_physical[-1] = replace(bundle.model_physical[-1], logical_call=1, attempt=2)
        report = KleeneVerifier().verify(bundle)
        repro = path.with_suffix(".zip")
        export_repro(bundle, repro)
        with ZipFile(repro) as z:
            redacted = z.read("trace.jsonl")
            assert b"/fixture" not in redacted
            assert all(
                not digest or digest.encode() not in redacted
                for v in bundle.tool_visible
                for digest in (getattr(v, "preview_sha256", None), getattr(v, "elided_args_sha256", None))
            )
        replay = path.with_name("redacted.jsonl")
        replay.write_bytes(redacted)
        assert KleeneVerifier().verify(read_jsonl(replay)).verdict == report.verdict
    return report


@pytest.mark.parametrize("mode", ["preview", "write"])
@pytest.mark.parametrize("tamper", [False, True])
def test_exact_request_rewrites(tmp_path, mode, tamper):
    report = collect(tmp_path / "observed.jsonl", mode, tamper)
    if tamper:
        assert report.verdict == "FAIL"
        assert report.first_failure.code == (
            "REQUEST_TOOL_RESULT_DRIFT" if mode == "preview" else "ARGS_RESULT_MISMATCH"
        )
    else:
        assert report.verdict == "UNKNOWN", report
        assert "UNCONFIRMED_REWRITE" in {f.code for f in report.findings}


@pytest.mark.parametrize("mode", ["preview", "write"])
@pytest.mark.parametrize("tamper", [False, True])
def test_retry_with_known_rewrite_still_checks_exact_values(tmp_path, mode, tamper):
    result = collect(tmp_path / "observed.jsonl", mode, tamper, retry=True)
    assert result.verdict == ("FAIL" if tamper else "UNKNOWN")
    if not tamper:
        assert "RETRY_BINDING_DRIFT" not in {f.code for f in result.findings}
