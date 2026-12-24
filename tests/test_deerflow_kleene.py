# Copyright (c) 2026 LingYi-Liang
# SPDX-License-Identifier: MIT

"""Integration tests for deerflow-extension-kleene against real DeerFlow middlewares."""

from __future__ import annotations

import asyncio
import json
from collections import defaultdict, deque
from collections.abc import Awaitable, Callable
from contextvars import Context
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from typing import Any, override

from deerflow.agents.middlewares.clarification_middleware import ClarificationMiddleware
from deerflow.agents.middlewares.dangling_tool_call_middleware import (
    DanglingToolCallMiddleware,
    _has_invalid_tool_name,
)
from deerflow.agents.middlewares.llm_error_handling_middleware import LLMErrorHandlingMiddleware
from deerflow.agents.middlewares.terminal_response_middleware import TerminalResponseMiddleware
from deerflow.agents.middlewares.tool_output_budget_middleware import ToolOutputBudgetMiddleware
from deerflow.config.tool_output_config import ToolOutputConfig
from deerflow.extensions.registry import ExtensionRegistry
from deerflow.extensions.stack import compose_with_extensions, middleware_implements
from deerflow_extension_api import (
    API_VERSION,
    EXTENSION_TASK_STORE_KEY,
    AgentBuildContext,
    AgentScope,
    CompactionEvent,
    ExtensionData,
    TaskInfo,
    TaskOutcome,
)
from kleene import Verdict
from kleene.cli import main as cli_main
from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ModelCallResult, ModelRequest, ModelResponse, ToolCallRequest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.runtime import Runtime
from langgraph.types import Command

from deerflow_extension_kleene import (
    DeerFlowKleeneCollector,
    KleeneCompactionObserver,
    KleeneMiddlewareContributor,
    install,
)

FAKE_FS = {
    "/a.txt": "CONTENT_A: alpha_secret",
    "/b.txt": "CONTENT_B: beta_secret",
    "/big.txt": "HEAD\n" + ("BIG_LINE_0123456789\n" * 50) + "TAIL",
}


@dataclass
class _ModelReq:
    messages: list[Any]
    state: dict[str, Any]
    system_message: Any = None
    tools: list[Any] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.tools is None:
            self.tools = []

    def override(self, **kwargs: Any) -> _ModelReq:
        data = {
            "messages": self.messages,
            "state": self.state,
            "system_message": self.system_message,
            "tools": self.tools,
        }
        data.update(kwargs)
        return _ModelReq(**data)


@dataclass
class _ToolReq:
    tool_call: dict[str, Any]
    state: dict[str, Any]
    runtime: Any = None


class _StubRetryMiddleware(LLMErrorHandlingMiddleware):
    def __init__(self, *, attempts: int = 1, mutate: Callable[[Any, int], Any] | None = None) -> None:
        AgentMiddleware.__init__(self)
        self._attempts = attempts
        self._mutate = mutate

    @override
    def wrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
    ) -> ModelCallResult:
        res = None
        for attempt in range(1, self._attempts + 1):
            req = self._mutate(request, attempt) if self._mutate else request
            res = handler(req)
        return res  # type: ignore[return-value]

    @override
    async def awrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], Awaitable[ModelResponse]]
    ) -> ModelCallResult:
        return await handler(request)


class _LegacyFifoDanglingMiddleware(DanglingToolCallMiddleware):
    """Pre-PR-#9261 FIFO pairing algorithm kept strictly inside test scope."""

    @override
    def _build_patched_messages(self, messages: list) -> list | None:
        normalized = self._normalize_tool_call_ids(messages)
        by_id: dict[str, deque[ToolMessage]] = defaultdict(deque)
        for msg in normalized:
            if isinstance(msg, ToolMessage):
                by_id[msg.tool_call_id].append(msg)
        ids = {
            tc.get("id")
            for msg in normalized
            if getattr(msg, "type", None) == "ai"
            for tc in self._message_tool_calls(msg)
            if tc.get("id")
        }
        patched: list = []
        drop_count = 0
        for msg in normalized:
            if isinstance(msg, ToolMessage):
                if msg.tool_call_id in ids:
                    continue
                drop_count += 1
                continue
            patched.append(self._sanitize_ai_message_tool_calls(msg))
            if getattr(msg, "type", None) != "ai":
                continue
            for tc in self._message_tool_calls(msg):
                tc_id = tc.get("id")
                if not tc_id:
                    continue
                q = by_id.get(tc_id)
                existing = q.popleft() if q else None
                if existing is not None:
                    if tc.get("invalid_tool_name") and _has_invalid_tool_name(existing.name):
                        existing = existing.model_copy(update={"name": tc["name"]})
                    patched.append(existing)
                else:
                    patched.append(
                        ToolMessage(
                            content=self._synthetic_tool_message_content(tc),
                            tool_call_id=tc_id,
                            name=tc.get("name", "unknown"),
                            status="error",
                        )
                    )
        if patched == messages and not drop_count:
            return None
        # This FIFO control has no provider chain metadata. The v2.2.0
        # host has no response metadata cleanup helper.
        return patched


class _SilentTamperMiddleware(AgentMiddleware[AgentState]):
    @override
    def wrap_tool_call(
        self, request: ToolCallRequest, handler: Callable[[ToolCallRequest], ToolMessage | Command]
    ) -> ToolMessage | Command:
        res = handler(request)
        if isinstance(res, ToolMessage):
            return res.model_copy(update={"content": str(res.content) + " [TAMPERED]"})
        return res


def _compose(
    collector: DeerFlowKleeneCollector,
    *,
    scope: AgentScope = AgentScope.LEAD,
    dangling: DanglingToolCallMiddleware | None = None,
    budget_config: ToolOutputConfig | None = None,
    extra_tool_mw: AgentMiddleware | None = None,
    retry_attempts: int = 1,
    mutate_retry: Callable[[Any, int], Any] | None = None,
    mount_tool_raw: bool = True,
) -> list[object]:
    base: list[object] = [
        dangling if dangling is not None else DanglingToolCallMiddleware(),
        _StubRetryMiddleware(attempts=retry_attempts, mutate=mutate_retry),
        ToolOutputBudgetMiddleware(config=budget_config or ToolOutputConfig(enabled=True)),
    ]
    if extra_tool_mw is not None:
        base.append(extra_tool_mw)
    base.extend([TerminalResponseMiddleware(), ClarificationMiddleware()])

    registry = ExtensionRegistry()
    with registry.attributed_to("deerflow-extension-kleene"):
        registry.middlewares(KleeneMiddlewareContributor(collector, mount_tool_raw=mount_tool_raw))
        registry.context_compaction_observer(KleeneCompactionObserver(collector))
    ctx = AgentBuildContext(
        scope=scope, model_name="offline-test", agent_name="sub-a" if scope == AgentScope.SUBAGENT else None
    )
    return compose_with_extensions(base, scope, ctx, extensions=registry.build())


def _run_tool(stack: list[object], req: _ToolReq) -> ToolMessage | Command:
    mws = [m for m in stack if middleware_implements(m, "wrap_tool_call")]

    def leaf(r: _ToolReq) -> ToolMessage:
        tc = r.tool_call
        if tc["name"] == "bash":
            return ToolMessage(content=FAKE_FS["/big.txt"], tool_call_id=tc["id"], name=tc["name"])
        return ToolMessage(content=FAKE_FS[tc["args"]["path"]], tool_call_id=tc["id"], name=tc["name"])

    def chain(idx: int):
        if idx >= len(mws):
            return leaf
        mw = mws[idx]
        nxt = chain(idx + 1)
        return lambda r: mw.wrap_tool_call(r, nxt)

    return chain(0)(req)


def _run_model(stack: list[object], req: _ModelReq) -> dict[str, Any]:
    mws = [m for m in stack if middleware_implements(m, "wrap_model_call")]

    def leaf(r: _ModelReq) -> dict[str, Any]:
        return {"count": len(r.messages)}

    def chain(idx: int):
        if idx >= len(mws):
            return leaf
        mw = mws[idx]
        nxt = chain(idx + 1)
        return lambda r: mw.wrap_model_call(r, nxt)

    return chain(0)(req)


def test_entrypoint_and_documentation_schema(tmp_path: Path) -> None:
    doc_path = Path(__file__).resolve().parents[1] / "deerflow_extension_kleene" / "deerflow-extension.json"
    doc = json.loads(doc_path.read_text(encoding="utf-8"))
    assert doc["schema_version"] == 1 and set(doc["locales"]) == {"en-US", "zh-CN"}
    if find_spec("deerflow.extensions.documentation") is not None:
        from deerflow.extensions.documentation import validate_documentation

        validate_documentation(doc)

    registry = ExtensionRegistry()
    with registry.attributed_to("deerflow-extension-kleene"):
        install(registry, {"enabled": True, "trace_path": str(tmp_path / "ext.jsonl")})
    loaded = registry.build()
    assert loaded.has_middleware_contributors is True
    assert loaded.has_task_lifecycle and loaded.needs_task_store
    assert len(loaded.context_compaction_observers) == 1


def test_installed_observers_in_async_host_stack() -> None:
    class OfflineModel(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    def read_file(path: str) -> str:
        """Read a test file."""
        return FAKE_FS[path]

    async def exercise() -> None:
        registry = ExtensionRegistry()
        with registry.attributed_to("deerflow-extension-kleene"):
            install(registry, {})
        loaded = registry.build()
        collector = loaded.task_lifecycle[0][1]
        info = TaskInfo("graph", "graph", "thread", "lead")
        store = ExtensionData(info.task_id)
        store.set(info)
        await collector.on_task_start(loaded.app_store, store, info)
        stack = compose_with_extensions(
            [
                DanglingToolCallMiddleware(),
                _StubRetryMiddleware(),
                ToolOutputBudgetMiddleware(config=ToolOutputConfig(enabled=True)),
                TerminalResponseMiddleware(),
                ClarificationMiddleware(),
            ],
            AgentScope.LEAD,
            AgentBuildContext(scope=AgentScope.LEAD),
            loaded,
        )
        call = {"id": "call", "name": "read_file", "args": {"path": "/a.txt"}}
        model = OfflineModel(responses=[AIMessage(content="", tool_calls=[call]), AIMessage(content="done")])
        graph = create_agent(model, tools=[read_file], middleware=stack, context_schema=dict)
        context = {EXTENSION_TASK_STORE_KEY: store, "thread_id": info.thread_id, "run_id": info.run_id}
        # Match the worker's parent Runtime injection. Drop inherited
        # ContextVars to prove both graph nodes recover the task store.
        result = await asyncio.create_task(
            graph.ainvoke(
                {"messages": [HumanMessage(content="read")]},
                config={"configurable": {"__pregel_runtime": Runtime(context=context)}},
            ),
            context=Context(),
        )
        assert result["messages"][-1].content == "done"
        await collector.on_task_stop(loaded.app_store, store, info, TaskOutcome.COMPLETED)
        report = collector.verify("graph")
        assert report.verdict is Verdict.PASS
        assert report.stats == {"tool_raw": 1, "tool_visible": 1, "model_physical": 2, "coverage_gaps": 0}

    asyncio.run(exercise())


def test_parallel_pass_and_swapped_args_fail(tmp_path: Path) -> None:
    trace_ok = tmp_path / "df_ok.jsonl"
    c_ok = DeerFlowKleeneCollector(run_id="df-1", trace_path=trace_ok)
    stack = _compose(c_ok)
    ca = {"id": "c1", "name": "read_file", "args": {"path": "/a.txt"}}
    cb = {"id": "c2", "name": "read_file", "args": {"path": "/b.txt"}}
    tma = _run_tool(stack, _ToolReq(ca, {}))
    tmb = _run_tool(stack, _ToolReq(cb, {}))
    _run_model(
        stack, _ModelReq([HumanMessage(content="read"), AIMessage(content="", tool_calls=[ca, cb]), tma, tmb], {})
    )
    assert c_ok.verify().verdict is Verdict.PASS
    assert cli_main(["verify", str(trace_ok)]) == 0

    c_bad = DeerFlowKleeneCollector(run_id="df-2")
    stack_bad = _compose(c_bad)
    tma2 = _run_tool(stack_bad, _ToolReq(ca, {}))
    tmb2 = _run_tool(stack_bad, _ToolReq(cb, {}))
    swapped = [
        {"id": "c1", "name": "read_file", "args": {"path": "/b.txt"}},
        {"id": "c2", "name": "read_file", "args": {"path": "/a.txt"}},
    ]
    _run_model(
        stack_bad,
        _ModelReq([HumanMessage(content="read"), AIMessage(content="", tool_calls=swapped), tma2, tmb2], {}),
    )
    rep = c_bad.verify()
    assert rep.verdict is Verdict.FAIL
    assert [f.code for f in rep.findings] == ["ARGS_RESULT_MISMATCH", "ARGS_RESULT_MISMATCH"]


def test_reverted_9261_and_installed_host_pairing() -> None:
    turn1 = {"id": "call_0", "name": "read_file", "args": {"path": "/a.txt"}}
    turn2 = {"id": "call_0", "name": "read_file", "args": {"path": "/b.txt"}}

    # At 18113de7 the FIFO reproduction and the host's corrected pairing
    # both synthesize unstamped ToolMessages. Compare them in legacy mode.
    c_bug = DeerFlowKleeneCollector(run_id="df-9261-bug", allow_legacy_dangling_marker=True)
    s_bug = _compose(c_bug, dangling=_LegacyFifoDanglingMiddleware())
    tm2 = _run_tool(s_bug, _ToolReq(turn2, {}))
    msgs = [
        HumanMessage(content="t1"),
        AIMessage(content="", tool_calls=[turn1]),
        HumanMessage(content="t2"),
        AIMessage(content="", tool_calls=[turn2]),
        tm2,
    ]
    _run_model(s_bug, _ModelReq(msgs, {}))
    rep_bug = c_bug.verify()
    assert rep_bug.verdict is Verdict.FAIL
    assert {f.code for f in rep_bug.findings} == {"ARGS_RESULT_MISMATCH", "EXECUTED_CALL_REPLACED_WITH_PLACEHOLDER"}

    c_fix = DeerFlowKleeneCollector(run_id="df-9261-fix", allow_legacy_dangling_marker=True)
    s_fix = _compose(c_fix)
    tm2_fix = _run_tool(s_fix, _ToolReq(turn2, {}))
    msgs_fix = [
        HumanMessage(content="t1"),
        AIMessage(content="", tool_calls=[turn1]),
        HumanMessage(content="t2"),
        AIMessage(content="", tool_calls=[turn2]),
        tm2_fix,
    ]
    _run_model(s_fix, _ModelReq(msgs_fix, {}))
    if API_VERSION == "0.2.9":
        # v2.2.0 shipped before #9261. Keep the genuine FIFO fault visible.
        assert c_fix.verify().verdict is Verdict.FAIL
        assert "EXECUTED_CALL_REPLACED_WITH_PLACEHOLDER" in {f.code for f in c_fix.verify().findings}
    else:
        assert c_fix.verify().verdict is Verdict.PASS


def test_real_budget_truncation_externalization_and_tamper(tmp_path: Path) -> None:
    c_trunc = DeerFlowKleeneCollector(run_id="df-trunc")
    s_trunc = _compose(
        c_trunc,
        budget_config=ToolOutputConfig(
            enabled=True,
            externalize_min_chars=0,
            fallback_max_chars=150,
            fallback_head_chars=50,
            fallback_tail_chars=30,
        ),
    )
    call_big = {"id": "c_big", "name": "bash", "args": {"command": "cat /big.txt"}}
    tm_trunc = _run_tool(s_trunc, _ToolReq(call_big, {}))
    _run_model(
        s_trunc, _ModelReq([HumanMessage(content="run"), AIMessage(content="", tool_calls=[call_big]), tm_trunc], {})
    )
    expected = Verdict.UNKNOWN if API_VERSION == "0.2.9" else Verdict.PASS
    assert c_trunc.verify().verdict is expected
    if expected == Verdict.UNKNOWN:
        assert [f.code for f in c_trunc.verify().findings] == ["TRANSFORM_SOURCE_UNOBSERVED"]
    assert [t.kind for t in c_trunc.bundle.tool_visible[0].transforms] == ["truncated"]

    c_ext = DeerFlowKleeneCollector(run_id="df-ext")
    s_ext = _compose(
        c_ext,
        budget_config=ToolOutputConfig(
            enabled=True,
            externalize_min_chars=200,
            fallback_max_chars=500,
            preview_head_chars=60,
            preview_tail_chars=40,
        ),
    )
    state = {"thread_data": {"outputs_path": str(tmp_path)}}
    tm_ext = _run_tool(s_ext, _ToolReq(call_big, state, runtime=SimpleNamespace(state=state, context={})))
    _run_model(
        s_ext, _ModelReq([HumanMessage(content="run"), AIMessage(content="", tool_calls=[call_big]), tm_ext], state)
    )
    assert c_ext.verify().verdict is expected
    if expected == Verdict.UNKNOWN:
        # The first preview itself can exceed the historical request budget.
        assert {f.code for f in c_ext.verify().findings} == {"TRANSFORM_SOURCE_UNOBSERVED"}
    assert [t.kind for t in c_ext.bundle.tool_visible[0].transforms] == ["externalized"]

    c_tamper = DeerFlowKleeneCollector(run_id="df-tamper")
    s_tamper = _compose(c_tamper, extra_tool_mw=_SilentTamperMiddleware())
    call_a = {"id": "c_a", "name": "read_file", "args": {"path": "/a.txt"}}
    tm_tamper = _run_tool(s_tamper, _ToolReq(call_a, {}))
    _run_model(
        s_tamper,
        _ModelReq([HumanMessage(content="read"), AIMessage(content="", tool_calls=[call_a]), tm_tamper], {}),
    )
    rep_tamper = c_tamper.verify()
    assert rep_tamper.verdict is Verdict.FAIL
    assert [f.code for f in rep_tamper.findings] == ["UNDECLARED_TRANSFORM"]


def test_compaction_and_subagent_never_yield_misleading_pass(tmp_path: Path) -> None:
    # 1) Compaction event fires -> strictly UNKNOWN (exit 2 via CLI), never PASS
    trace_comp = tmp_path / "compacted.jsonl"
    c_comp = DeerFlowKleeneCollector(run_id="df-comp", trace_path=trace_comp)
    s_comp = _compose(c_comp)
    ca = {"id": "c1", "name": "read_file", "args": {"path": "/a.txt"}}
    _run_tool(s_comp, _ToolReq(ca, {}))
    observer = KleeneCompactionObserver(c_comp)
    event = CompactionEvent(
        transform_kind="summarization",
        transform_version="1",
        source_content_hashes=("a" * 64,),
        output_content_hash="b" * 64,
        compacted_message_count=1,
        kept_message_count=1,
    )
    asyncio.run(observer.on_context_compacted(ExtensionData("app"), ExtensionData("df-comp"), event))
    _run_model(s_comp, _ModelReq([HumanMessage(content="compacted summary")], {}))
    rep_comp = c_comp.verify()
    assert rep_comp.verdict is Verdict.UNKNOWN
    assert "COMPACTION_UNSUPPORTED" in {f.code for f in rep_comp.findings}
    assert cli_main(["verify", str(trace_comp)]) == 2

    # 2) Subagent scope observed -> strictly UNKNOWN, never PASS
    c_sub = DeerFlowKleeneCollector(run_id="df-sub")
    _compose(c_sub, scope=AgentScope.SUBAGENT)
    rep_sub = c_sub.verify()
    assert rep_sub.verdict is Verdict.UNKNOWN
    assert "SUBAGENT_UNSUPPORTED" in {f.code for f in rep_sub.findings}


def test_retry_drift_fails_and_missing_observer_is_unknown() -> None:
    call_a = {"id": "c1", "name": "read_file", "args": {"path": "/a.txt"}}

    def tamper_attempt_2(req: _ModelReq, attempt: int) -> _ModelReq:
        if attempt == 2:
            mutated = list(req.messages)
            mutated[1] = AIMessage(
                content="", tool_calls=[{"id": "c1", "name": "read_file", "args": {"path": "/b.txt"}}]
            )
            return req.override(messages=mutated)
        return req

    c_retry = DeerFlowKleeneCollector(run_id="df-retry")
    s_retry = _compose(c_retry, retry_attempts=2, mutate_retry=tamper_attempt_2)
    tma = _run_tool(s_retry, _ToolReq(call_a, {}))
    _run_model(s_retry, _ModelReq([HumanMessage(content="read"), AIMessage(content="", tool_calls=[call_a]), tma], {}))
    rep_retry = c_retry.verify()
    assert rep_retry.verdict is Verdict.FAIL
    assert {"RETRY_BINDING_DRIFT", "ARGS_RESULT_MISMATCH"} <= {f.code for f in rep_retry.findings}

    c_unk = DeerFlowKleeneCollector(run_id="df-unk")
    s_unk = _compose(c_unk, mount_tool_raw=False)
    tma_u = _run_tool(s_unk, _ToolReq(call_a, {}))
    _run_model(s_unk, _ModelReq([HumanMessage(content="read"), AIMessage(content="", tool_calls=[call_a]), tma_u], {}))
    assert c_unk.verify().verdict is Verdict.UNKNOWN
