# Copyright (c) 2026 LingYi-Liang
# SPDX-License-Identifier: MIT

"""Exercise the async observer chain with real LangChain requests and LangGraph runtimes."""

from __future__ import annotations

import asyncio
from contextvars import Context
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import deerflow_extension_api as api
import pytest
from deerflow_extension_api import (
    EXTENSION_TASK_STORE_KEY,
    AgentBuildContext,
    AgentScope,
    CompactionEvent,
    ContentKind,
    ExtensionData,
    ExtensionRegistry,
    Placement,
    TaskInfo,
    TaskOutcome,
    provenance_kwargs,
)
from kleene import KleeneVerifier, Verdict, content_sha256, read_jsonl
from kleene.cli import main as cli_main
from langchain.agents.middleware.types import ModelRequest, ModelResponse, ToolCallRequest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.prebuilt import ToolRuntime
from langgraph.runtime import ExecutionInfo, Runtime
from langgraph.types import Command

from deerflow_extension_kleene import DeerFlowKleeneCollector, install
from deerflow_extension_kleene.adapter import (
    KleeneMiddlewareContributor,
    ModelLogicalObserverMiddleware,
    ModelPhysicalObserverMiddleware,
    ToolRawObserverMiddleware,
    ToolVisibleObserverMiddleware,
)

APP = ExtensionData("app")
COMPACTION = CompactionEvent("summary", "1", ("a" * 64,), "b" * 64, 1, 1)


def _call(value: str, call_id: str = "shared") -> dict:
    return {"id": call_id, "name": "read", "args": {"path": value}, "type": "tool_call"}


def _result(call: dict) -> ToolMessage:
    return ToolMessage(content=call["args"]["path"], tool_call_id=call["id"], name=call["name"])


class _Stack:
    """Reuse the exact registrations from one installation across executions."""

    def __init__(self, **config):
        registry = Mock(spec=ExtensionRegistry)
        install(registry, config)
        self.collector: DeerFlowKleeneCollector = registry.task_lifecycle.call_args.args[0]
        self.compaction = registry.context_compaction_observer.call_args.args[0]
        self.contributor = registry.middlewares.call_args.args[0]
        placements = self.contributor.contribute_middlewares(APP, AgentBuildContext(scope=AgentScope.LEAD))
        by_stage = {p.placement: p.middleware for p in placements}
        self.visible = by_stage[Placement.TOOL_VISIBLE]
        self.raw = by_stage[Placement.TOOL_RAW]
        self.logical = by_stage[Placement.MODEL_LOGICAL]
        self.physical = by_stage[Placement.MODEL_PHYSICAL]

    async def start(self, run_id: str, thread_id: str = "thread") -> dict:
        info = TaskInfo(run_id, run_id, thread_id, "lead")
        store = ExtensionData(info.task_id)
        store.set(info)
        await self.collector.on_task_start(APP, store, info)
        return {EXTENSION_TASK_STORE_KEY: store, "run_id": run_id, "thread_id": thread_id}

    async def stop(self, context: dict, outcome: TaskOutcome = TaskOutcome.COMPLETED) -> None:
        store = context[EXTENSION_TASK_STORE_KEY]
        # The worker dispatches task stop in a separate asyncio task.
        await asyncio.create_task(self.collector.on_task_stop(APP, store, store.get(TaskInfo), outcome))

    async def tool(self, context: dict, call: dict, *, config=None, result=None, barrier=None, delegate=False):
        runtime = ToolRuntime(
            state={},
            context=context,
            config=config or {},
            stream_writer=lambda _: None,
            tool_call_id=call["id"],
            store=None,
        )
        request = ToolCallRequest(tool_call=call, tool=None, state={}, runtime=runtime)
        response = result if result is not None else _result(call)
        snapshot = response.model_copy(deep=True) if isinstance(response, ToolMessage) else None

        async def execute(req):
            assert req is request
            await asyncio.sleep(0)
            if delegate:
                self.contributor.contribute_middlewares(APP, AgentBuildContext(scope=AgentScope.SUBAGENT))
            return response

        async def inner(req):
            # Force both visible observers to enter before either raw observer.
            if barrier:
                await barrier.wait()
            return await self.raw.awrap_tool_call(req, execute)

        assert await self.visible.awrap_tool_call(request, inner) is response
        assert request.tool_call is call and request.runtime is runtime
        if snapshot is not None:
            assert response == snapshot
        return response

    async def model(self, context: dict, messages: list, *, attempts=1, execution_info=None):
        request = ModelRequest(
            model=FakeListChatModel(responses=["ok"]),
            messages=messages,
            runtime=Runtime(context=context, execution_info=execution_info),
        )
        response = ModelResponse(result=[AIMessage(content="ok")])
        snapshot = [m.model_copy(deep=True) for m in messages]

        async def provider(req):
            assert req is request
            await asyncio.sleep(0)
            return response

        async def retry(req):
            for _ in range(attempts):
                await asyncio.sleep(0)
                assert await self.physical.awrap_model_call(req, provider) is response
            return response

        assert await self.logical.awrap_model_call(request, retry) is response
        assert request.messages == snapshot

    async def turn(self, context: dict, value: str, *, barrier=None, tamper=False, delegate=False):
        call = _call(value)
        result = await self.tool(context, call, barrier=barrier, delegate=delegate)
        delivered = _result(_call("changed")) if tamper else result
        await self.model(context, [AIMessage(content="", tool_calls=[call]), delivered])


def test_sequential_runs_compaction_subagent_and_late_delivery(tmp_path: Path) -> None:
    async def exercise():
        stack = _Stack(trace_path=tmp_path / "traces", observe_subagents=False)
        a = await stack.start("a")
        await stack.turn(a, "alpha")
        child = TaskInfo("child", "a", "thread", "subagent", parent_task_id="a")
        child_store = ExtensionData("child")
        child_store.set(child)
        # No inherited ContextVar, as with a notification dispatched from a separate loop.
        await asyncio.create_task(stack.collector.on_task_start(APP, child_store, child), context=Context())
        assert stack.contributor.contribute_middlewares(APP, AgentBuildContext(scope=AgentScope.SUBAGENT)) == []
        await stack.collector.on_task_stop(APP, child_store, child, TaskOutcome.COMPLETED)
        await stack.stop(a)
        b = await stack.start("b")
        await stack.turn(b, "beta")
        await stack.compaction.on_context_compacted(APP, a[EXTENSION_TASK_STORE_KEY], COMPACTION)
        await stack.compaction.on_context_compacted(APP, ExtensionData("detached"), COMPACTION)
        await stack.stop(b)
        report = stack.collector.verify("a")
        assert report.verdict is Verdict.UNKNOWN
        assert [f.code for f in report.findings] == ["SUBAGENT_UNSUPPORTED", "COMPACTION_UNSUPPORTED"]
        assert stack.collector.verify("b").verdict is Verdict.PASS
        return stack.collector

    collector = asyncio.run(exercise())
    paths = list((tmp_path / "traces").glob("*.jsonl"))
    assert len(paths) == 2
    seen = set()
    for path in paths:
        bundle = read_jsonl(path)
        run_id = bundle.tool_raw[0].run_id
        seen.add(run_id)
        assert bundle == collector.bundle_for(run_id)
        assert len(bundle.tool_raw) == len(bundle.tool_visible) == len(bundle.model_physical) == 1
        assert bundle.tool_raw[0].exec_seq == bundle.tool_visible[0].exec_seq == 1
        assert bundle.model_physical[0].logical_call == 1
        assert KleeneVerifier().verify(bundle) == collector.verify(run_id)
        assert cli_main(["verify", str(path)]) == (2 if run_id == "a" else 0)
    assert seen == {"a", "b"}


def test_overlapping_runs_same_call_id_and_failure_beats_compaction(tmp_path: Path) -> None:
    async def exercise():
        stack = _Stack(trace_path=tmp_path / "run.jsonl")
        barrier = asyncio.Barrier(2)

        async def run(name):
            context = await stack.start(name, thread_id=f"thread-{name}")
            await stack.turn(context, name, barrier=barrier, tamper=name == "a")
            if name == "a":
                if hasattr(COMPACTION, "run_id"):
                    event = replace(COMPACTION, thread_id="thread-a", run_id="a")
                    store = ExtensionData("event")
                else:
                    event, store = COMPACTION, context[EXTENSION_TASK_STORE_KEY]
                await stack.compaction.on_context_compacted(APP, store, event)
            await stack.stop(context)

        await asyncio.gather(run("a"), run("b"))
        report = stack.collector.verify("a")
        assert report.verdict is Verdict.FAIL
        assert {"REQUEST_TOOL_RESULT_DRIFT", "COMPACTION_UNSUPPORTED"} <= {f.code for f in report.findings}
        assert stack.collector.verify("b").verdict is Verdict.PASS
        for name in ("a", "b"):
            bundle = stack.collector.bundle_for(name)
            assert [r.raw_sha256 for r in bundle.tool_raw] == [content_sha256(name)]
            assert [r.exec_seq for r in bundle.tool_visible] == [1]
            assert [(r.logical_call, r.attempt) for r in bundle.model_physical] == [(1, 1)]

    asyncio.run(exercise())
    files = list(tmp_path.glob("*.jsonl"))
    assert len(files) == 2 and tmp_path / "run.jsonl" in files
    assert {cli_main(["verify", str(path)]) for path in files} == {0, 1}


def test_task_store_is_authoritative_across_restarts_and_late_events(tmp_path: Path) -> None:
    async def exercise():
        stack = _Stack(trace_path=tmp_path / "records.jsonl")
        first = await stack.start("reused")
        await stack.turn(first, "before")
        await stack.stop(first, TaskOutcome.ABORTED)
        second = await stack.start("reused")
        await stack.turn(second, "after")
        await stack.compaction.on_context_compacted(APP, first[EXTENSION_TASK_STORE_KEY], COMPACTION)
        await stack.stop(second)
        assert stack.collector.verify("reused").verdict is Verdict.PASS

    asyncio.run(exercise())
    assert cli_main(["verify", str(tmp_path / "records.jsonl")]) == 2
    assert [cli_main(["verify", str(path)]) for path in tmp_path.glob("records-*.jsonl")] == [0]


def test_task_and_thread_ids_disambiguate_overlapping_runs() -> None:
    async def exercise():
        stack = _Stack(observe_subagents=False)
        collector = stack.collector
        stores = []
        for thread in ("one", "two", "three"):
            info = TaskInfo(f"task-{thread}", "same", thread, "lead")
            store = ExtensionData(info.task_id)
            store.set(info)
            stores.append(store)
            await collector.on_task_start(APP, store, info)
            # A runtime can contain stale caller-supplied values. The host store wins.
            await stack.turn({EXTENSION_TASK_STORE_KEY: store, "run_id": "wrong"}, thread)
        if hasattr(COMPACTION, "task_id"):
            await stack.compaction.on_context_compacted(
                APP, ExtensionData("event"), replace(COMPACTION, task_id="task-one")
            )
            await stack.compaction.on_context_compacted(
                APP, ExtensionData("event"), replace(COMPACTION, thread_id="two")
            )
        else:
            for store in stores[:2]:
                await stack.compaction.on_context_compacted(APP, store, COMPACTION)
        child = TaskInfo("child", "child-run", "one", "subagent", parent_task_id="task-one")
        await asyncio.create_task(collector.on_task_start(APP, ExtensionData("child"), child), context=Context())
        for store in stores:
            await stack.stop({EXTENSION_TASK_STORE_KEY: store})
        with pytest.raises(KeyError):
            collector.verify("same")
        assert {f.code for f in collector.verify("same", thread_id="one").findings} == {
            "COMPACTION_UNSUPPORTED",
            "SUBAGENT_UNSUPPORTED",
        }
        assert collector.verify("same", thread_id="two").verdict is Verdict.UNKNOWN
        assert collector.verify("same", thread_id="three").verdict is Verdict.PASS
        for thread in ("one", "two", "three"):
            bundle = collector.bundle_for("same", thread_id=thread)
            assert [r.raw_sha256 for r in bundle.tool_raw] == [content_sha256(thread)]

    asyncio.run(exercise())


def test_unbound_build_and_detached_compaction_do_not_create_traces(tmp_path: Path) -> None:
    async def exercise():
        stack = _Stack(trace_path=tmp_path)
        stack.contributor.contribute_middlewares(APP, AgentBuildContext(scope=AgentScope.SUBAGENT))
        await stack.compaction.on_context_compacted(APP, ExtensionData("detached"), COMPACTION)
        assert not list(tmp_path.iterdir())
        # Even if lifecycle notification was skipped, the seeded store is enough.
        store = ExtensionData("seeded")
        store.set(TaskInfo("seeded", "seeded", "one", "lead"))
        await stack.turn({EXTENSION_TASK_STORE_KEY: store}, "observed")
        assert stack.collector.verify("seeded").verdict is Verdict.PASS
        await stack.compaction.on_context_compacted(APP, store, COMPACTION)
        assert stack.collector.verify("seeded").verdict is Verdict.UNKNOWN
        assert len(list(tmp_path.glob("*.jsonl"))) == 1
        await stack.stop({EXTENSION_TASK_STORE_KEY: store})
        # A fresh store can have the same IDs on a continuation. The host
        # may skip start again if another extension spends the hook budget.
        resumed = ExtensionData("seeded")
        resumed.set(replace(store.get(TaskInfo), resumed=True))
        await stack.turn({EXTENSION_TASK_STORE_KEY: resumed}, "resumed")
        await stack.stop({EXTENSION_TASK_STORE_KEY: resumed})
        assert stack.collector.verify("seeded").verdict is Verdict.PASS
        assert len(list(tmp_path.glob("*.jsonl"))) == 2

    asyncio.run(exercise())


def test_mounts_are_specific_to_the_contributed_stack() -> None:
    async def exercise():
        stack = _Stack()
        await stack.turn({"run_id": "full"}, "ok")
        incomplete = KleeneMiddlewareContributor(stack.collector, mount_tool_raw=False)
        placements = incomplete.contribute_middlewares(APP, AgentBuildContext(scope=AgentScope.LEAD))
        by_stage = {p.placement: p.middleware for p in placements}
        stack.logical = by_stage[Placement.MODEL_LOGICAL]
        stack.physical = by_stage[Placement.MODEL_PHYSICAL]
        await stack.model({"run_id": "partial"}, [HumanMessage(content="hello")])
        assert stack.collector.verify("full").verdict is Verdict.PASS
        report = stack.collector.verify("partial")
        assert report.verdict is Verdict.UNKNOWN
        assert [f.code for f in report.findings] == ["MISSING_OBSERVER_STAGE"]

    asyncio.run(exercise())


def test_parallel_tools_and_concurrent_logical_retries() -> None:
    async def exercise():
        stack = _Stack()
        context = await stack.start("parallel")
        calls = [_call("left", "l"), _call("right", "r")]
        barrier = asyncio.Barrier(2)
        results = await asyncio.gather(*(stack.tool(context, call, barrier=barrier) for call in calls))
        messages = [AIMessage(content="", tool_calls=calls), *results]
        await asyncio.gather(stack.model(context, messages, attempts=2), stack.model(context, messages, attempts=2))
        await stack.stop(context)
        bundle = stack.collector.bundle_for("parallel")
        assert {r.tool_call_id: r.exec_seq for r in bundle.tool_raw} == {"l": 1, "r": 2}
        assert {r.tool_call_id: r.exec_seq for r in bundle.tool_visible} == {"l": 1, "r": 2}
        assert sorted((r.logical_call, r.attempt) for r in bundle.model_physical) == [(1, 1), (1, 2), (2, 1), (2, 2)]
        assert stack.collector.verify("parallel").verdict is Verdict.PASS

    asyncio.run(exercise())


def test_completed_and_standalone_retention_preserve_live_runs() -> None:
    async def exercise():
        stack = _Stack()
        collector = stack.collector
        live = await stack.start("live")
        await stack.turn(live, "pinned")
        for index in range(collector.MAX_RECENT_RUNS + 4):
            context = await stack.start(str(index))
            await stack.model(context, [HumanMessage(content="prompt")])
            await stack.stop(context, TaskOutcome.FAILED if index % 2 else TaskOutcome.COMPLETED)
        with pytest.raises(KeyError):
            collector.verify("0")
        assert collector.verify(str(index)).verdict is Verdict.PASS
        for index in range(collector.MAX_RECENT_RUNS + 4):
            await stack.model({"run_id": f"direct-{index}"}, [HumanMessage(content="hello")])
        with pytest.raises(KeyError):
            collector.verify("direct-0")
        assert collector.verify("live").verdict is Verdict.PASS
        await stack.stop(live)
        assert not collector._live
        assert len(collector._recent) == collector.MAX_RECENT_RUNS

    asyncio.run(exercise())


@pytest.mark.parametrize(
    ("config", "stamped", "placeholder"),
    [({}, False, False), ({"allow_legacy_dangling_marker": True}, False, True), ({}, True, True)],
)
def test_interrupted_error_needs_provenance_or_explicit_opt_in(config, stamped, placeholder) -> None:
    async def exercise():
        stack = _Stack(**config)
        context = await stack.start("error")
        call = _call("a")
        error = ToolMessage(
            content="[Tool call was interrupted by the remote server]",
            status="error",
            name="read",
            tool_call_id=call["id"],
            additional_kwargs=provenance_kwargs(ContentKind.MIDDLEWARE_INJECTION, "dangling_tool_call")
            if stamped
            else {},
        )
        messages = [AIMessage(content="", tool_calls=[call]), error]
        await stack.model(context, messages)
        record = stack.collector.bundle.model_physical[0]
        assert record.messages[-1].is_interrupted_placeholder is placeholder
        # No execution observed. A real error must not be silently exempted.
        report = stack.collector.verify()
        assert report.verdict is (Verdict.PASS if placeholder else Verdict.UNKNOWN)
        await stack.stop(context)
        if not placeholder:
            assert [f.code for f in report.findings] == ["UNOBSERVED_TOOL_RESULT_IN_REQUEST"]
            context = await stack.start("executed-error")
            await stack.tool(context, call, result=error)
            await stack.model(context, messages)
            assert stack.collector.verify().verdict is Verdict.PASS
            await stack.stop(context)

    asyncio.run(exercise())


def test_standalone_scopes_and_config_without_lifecycle() -> None:
    async def exercise():
        stack = _Stack()
        collector = stack.collector

        async def unlabelled(name):
            with collector.run_scope(name):
                await stack.turn({}, name)
                if name == "a":
                    stack.contributor.contribute_middlewares(APP, AgentBuildContext(scope=AgentScope.SUBAGENT))

        await asyncio.gather(unlabelled("a"), unlabelled("b"))
        assert collector.verify("a").verdict is Verdict.UNKNOWN
        assert collector.verify("b").verdict is Verdict.PASS

        call = _call("config")
        ids = {"run_id": "configured", "thread_id": "t"}
        result = await stack.tool({}, call, config={"configurable": ids})
        await stack.model(
            {},
            [AIMessage(content="", tool_calls=[call]), result],
            execution_info=ExecutionInfo("checkpoint", "", "node-local", **ids),
        )
        assert collector.verify("configured", thread_id="t").verdict is Verdict.PASS
        await stack.turn({"task_id": "task"}, "task")
        await stack.turn({"thread_id": "thread"}, "thread")
        assert collector.verify("task").verdict is collector.verify("thread").verdict is Verdict.PASS

    asyncio.run(exercise())


def test_standalone_delegation_binds_the_outer_tool_run() -> None:
    async def exercise():
        stack = _Stack()
        await asyncio.gather(
            stack.turn({"run_id": "parent"}, "alpha", delegate=True),
            stack.turn({"run_id": "other"}, "beta"),
        )
        report = stack.collector.verify("parent")
        assert report.verdict is Verdict.UNKNOWN
        assert [f.code for f in report.findings] == ["SUBAGENT_UNSUPPORTED"]
        assert stack.collector.verify("other").verdict is Verdict.PASS

    asyncio.run(exercise())


def test_direct_observers_command_selects_only_matching_tool_result() -> None:
    async def exercise():
        stack = _Stack()
        collector = DeerFlowKleeneCollector(run_id="direct")
        stack.visible = ToolVisibleObserverMiddleware(collector)
        stack.raw = ToolRawObserverMiddleware(collector)
        stack.logical = ModelLogicalObserverMiddleware(collector)
        stack.physical = ModelPhysicalObserverMiddleware(collector)
        call = _call("expected")
        message = _result(call)
        unrelated = _result(_call("unrelated", "old"))
        command = Command(update={"messages": [unrelated, message]})
        await stack.tool({}, call, result=command)
        await stack.model({}, [AIMessage(content="", tool_calls=[call]), message])
        assert collector.verify().verdict is Verdict.PASS
        assert [r.tool_call_id for r in collector.bundle.tool_raw] == ["shared"]
        assert [r.visible_sha256 for r in collector.bundle.tool_visible] == [content_sha256("expected")]

    asyncio.run(exercise())


def test_inflight_standalone_runs_survive_recent_eviction_above_cap() -> None:
    async def exercise():
        stack = _Stack()
        collector = stack.collector
        slow_entered = asyncio.Event()
        release_slow = asyncio.Event()
        slow_call = _call("slow")

        class _Gate:
            async def wait(self) -> None:
                slow_entered.set()
                await release_slow.wait()

        async def run_slow():
            res = await stack.tool({"run_id": "slow"}, slow_call, barrier=_Gate())
            await stack.model({"run_id": "slow"}, [AIMessage(content="", tool_calls=[slow_call]), res])

        slow_task = asyncio.create_task(run_slow())
        await slow_entered.wait()

        # Exceed MAX_RECENT_RUNS while the slow standalone tool call is in flight
        # between TOOL_VISIBLE entry and TOOL_RAW resolution.
        for index in range(collector.MAX_RECENT_RUNS + 4):
            await stack.model({"run_id": f"burst-{index}"}, [HumanMessage(content="burst")])

        release_slow.set()
        await slow_task

        report = collector.verify("slow")
        assert report.verdict is Verdict.PASS
        assert report.stats == {"tool_raw": 1, "tool_visible": 1, "model_physical": 1, "coverage_gaps": 0}
        assert not collector._inflight
        assert len(collector._recent) == collector.MAX_RECENT_RUNS

    asyncio.run(exercise())


def test_trace_io_error_does_not_abort_tool_call(tmp_path: Path) -> None:
    async def exercise():
        trace_dir = tmp_path / "traces"
        stack = _Stack(trace_path=trace_dir)
        # Path becomes an invalid regular file after collector initialization.
        trace_dir.write_text("blocking file", encoding="utf-8")

        context = await stack.start("io-err")
        call = _call("payload")
        expected = _result(call)
        returned = await stack.tool(context, call, result=expected)
        assert returned is expected
        await stack.model(context, [AIMessage(content="", tool_calls=[call]), returned])
        await stack.stop(context)

        report = stack.collector.verify("io-err")
        assert report.verdict is Verdict.UNKNOWN
        assert [f.code for f in report.findings] == ["TRACE_IO_ERROR"]
        assert report.stats["tool_raw"] == 1 and report.stats["tool_visible"] == 1

    asyncio.run(exercise())


def test_default_read_accessors_do_not_mutate_or_evict_recent_runs() -> None:
    async def exercise():
        stack = _Stack()
        collector = stack.collector
        with pytest.raises(KeyError):
            _ = collector.bundle
        with pytest.raises(KeyError):
            collector.verify()

        for index in range(collector.MAX_RECENT_RUNS):
            await stack.model({"run_id": f"named-{index}"}, [HumanMessage(content="ok")])

        # Reading missing default must not create an empty run or evict named-0.
        with pytest.raises(KeyError):
            _ = collector.bundle
        with pytest.raises(KeyError):
            collector.verify()
        assert collector.verify("named-0").verdict is Verdict.PASS
        assert len(collector._recent) == collector.MAX_RECENT_RUNS

    asyncio.run(exercise())


def test_reused_ids_in_history_report_first_error_without_payloads(tmp_path: Path) -> None:
    async def exercise():
        stack = _Stack(trace_path=tmp_path, report_language="zh")
        context = await stack.start("poll")
        call = _call("private-argument")
        first = await stack.tool(context, call, result=_result(_call("private-first")))
        earlier = AIMessage("", tool_calls=[call])
        await stack.model(context, [earlier, first])
        second = await stack.tool(context, call, result=_result(_call("private-second")))
        await stack.model(context, [earlier, second, AIMessage("", tool_calls=[call]), first])
        assert not list(tmp_path.glob("*.report.txt"))
        await stack.stop(context)
        [trace] = tmp_path.glob("*.jsonl")
        snapshot = read_jsonl(trace)
        assert [r.visible_count for r in snapshot.model_physical] == [1, 2]
        assert KleeneVerifier().verify(snapshot) == stack.collector.verify("poll")
        report = trace.with_suffix(".report.txt").read_text(encoding="utf-8")
        assert "FAIL" in report and "第 2 次请求" in report and "下一步" in report
        assert "private-" not in trace.read_text(encoding="utf-8") + report
        assert "REQUEST_TOOL_RESULT_DRIFT" in report

    asyncio.run(exercise())


def test_late_compaction_refreshes_its_own_report(tmp_path: Path) -> None:
    async def exercise():
        stack = _Stack(trace_path=tmp_path, report_language="en")
        a = await stack.start("first")
        await stack.turn(a, "one")
        await stack.stop(a)
        [earlier] = tmp_path.glob("*.report.txt")
        assert earlier.read_text(encoding="utf-8").startswith("PASS")
        b = await stack.start("next")
        await stack.turn(b, "two")
        await stack.stop(b)
        await stack.compaction.on_context_compacted(APP, a[EXTENSION_TASK_STORE_KEY], COMPACTION)
        assert earlier.read_text(encoding="utf-8").startswith("UNKNOWN")
        [later] = set(tmp_path.glob("*.report.txt")) - {earlier}
        assert later.read_text(encoding="utf-8").startswith("PASS")

    asyncio.run(exercise())


def test_report_is_opt_in_and_cannot_overwrite_existing_files(tmp_path: Path) -> None:
    async def exercise():
        stack = _Stack(trace_path=tmp_path)
        ctx = await stack.start("plain")
        await stack.turn(ctx, "value")
        await stack.stop(ctx)
        assert not list(tmp_path.glob("*.report.txt"))
        occupied = tmp_path / "run.report.txt"
        occupied.write_text("keep", encoding="utf-8")
        enabled = _Stack(trace_path=tmp_path / "run.jsonl", report_language="en")
        ctx = await enabled.start("report")
        await enabled.turn(ctx, "value")
        await enabled.stop(ctx)
        assert occupied.read_text(encoding="utf-8") == "keep"
        assert enabled.collector.verify("report").verdict is Verdict.PASS

    asyncio.run(exercise())


def test_report_errors_cannot_interrupt_lifecycle(tmp_path: Path, monkeypatch, caplog):
    def fail(*args, **kwargs):
        raise OSError("sensitive/path")

    async def exercise():
        stack = _Stack(trace_path=tmp_path, report_language="zh")
        ctx = await stack.start("failure")
        await stack.turn(ctx, "value")
        monkeypatch.setattr("deerflow_extension_kleene.adapter.diagnose", fail)
        await stack.stop(ctx)
        assert stack.collector.verify("failure").verdict is Verdict.PASS
        assert "report" in caplog.text.lower() and "sensitive/path" not in caplog.text

    asyncio.run(exercise())


def test_log_only_report_needs_no_trace_directory(caplog, tmp_path):
    async def exercise():
        stack = _Stack(report_language="zh")
        ctx = await stack.start("only-log")
        await stack.turn(ctx, "secret-path", tamper=True)
        await stack.stop(ctx)
        assert "REQUEST_TOOL_RESULT_DRIFT" in caplog.text
        assert "secret-path" not in caplog.text and "下一步" in caplog.text

    asyncio.run(exercise())


@pytest.mark.parametrize("alerts", [False, True, {"repeat": 3}])
def test_invalid_report_language_rejected(alerts):
    with pytest.raises(ValueError, match="report_language"):
        _Stack(report_language="yes", live_alerts=alerts)


@pytest.mark.parametrize(
    ("outcome", "word"),
    [(TaskOutcome.COMPLETED, "已完成"), (TaskOutcome.FAILED, "失败"), (TaskOutcome.ABORTED, "已中止")],
)
def test_host_status_is_separate_from_verification(outcome, word, tmp_path):
    async def exercise():
        stack = _Stack(trace_path=tmp_path, report_language="zh")
        ctx = await stack.start("lead")
        await stack.turn(ctx, "demo")
        await stack.stop(ctx, outcome)
        [trace] = tmp_path.glob("*.jsonl")
        text = trace.with_suffix(".report.txt").read_text(encoding="utf-8")
        assert text.startswith("PASS") and "数据真伪" in text
        assert f"宿主任务 · {word}" in text
        b = read_jsonl(trace)
        assert b.host_outcome == outcome.value
        assert b == stack.collector.bundle_for("lead")
        assert KleeneVerifier().verify(b).verdict == Verdict.PASS
        await stack.compaction.on_context_compacted(APP, ctx[EXTENSION_TASK_STORE_KEY], COMPACTION)
        updated = trace.with_suffix(".report.txt").read_text(encoding="utf-8")
        assert updated.startswith("UNKNOWN") and f"宿主任务 · {word}" in updated

    asyncio.run(exercise())


@pytest.mark.parametrize("asynchronous", [False, True])
def test_unhashable_block_cannot_interrupt_the_host_or_leave_a_pass(asynchronous, tmp_path):
    async def exercise():
        stack = _Stack(trace_path=tmp_path, report_language="en")
        ctx = await stack.start("mixed")
        await stack.turn(ctx, "first")
        call = _call("second", "b")
        # Accepted by LangChain, but the mixed key types cannot be sorted for canonical JSON.
        metadata = {1: "private-row", "count": 1}
        message = ToolMessage(
            content=[{"type": "text", "text": "ok", "metadata": metadata}], tool_call_id="b", name="read"
        )
        before = message.model_dump_json()
        tool_request = ToolCallRequest(tool_call=call, tool=None, state={}, runtime=Runtime(context=ctx))
        model_request = ModelRequest(
            model=FakeListChatModel(responses=["ok"]),
            messages=[AIMessage(content="", tool_calls=[call]), message],
            runtime=Runtime(context=ctx),
        )
        answer = ModelResponse(result=[AIMessage(content="ok")])
        handler = AsyncMock if asynchronous else Mock
        tool = handler(return_value=message)
        model = handler(return_value=answer)
        if asynchronous:
            assert (
                await stack.visible.awrap_tool_call(tool_request, lambda req: stack.raw.awrap_tool_call(req, tool))
                is message
            )
            assert await stack.physical.awrap_model_call(model_request, model) is answer
        else:
            assert (
                stack.visible.wrap_tool_call(tool_request, lambda req: stack.raw.wrap_tool_call(req, tool)) is message
            )
            assert stack.physical.wrap_model_call(model_request, model) is answer
        tool.assert_called_once_with(tool_request)
        model.assert_called_once_with(model_request)
        assert message.model_dump_json() == before
        await stack.stop(ctx)
        [trace] = tmp_path.glob("*.jsonl")
        bundle = read_jsonl(trace)
        assert bundle == stack.collector.bundle_for("mixed")
        assert KleeneVerifier().verify(bundle).verdict is Verdict.UNKNOWN
        assert {g.details["stage"] for g in bundle.coverage_gaps} == {"tool_raw", "tool_visible", "model_physical"}
        report = trace.with_suffix(".report.txt").read_text("utf8")
        assert report.startswith("UNKNOWN") and "PARTIAL_HISTORY" in report
        assert "private-row" not in trace.read_text("utf8") + report

    asyncio.run(exercise())


def test_host_handler_errors_are_not_consumed_by_observer_guard():
    stack = _Stack()
    error = RuntimeError("host failure")
    tool = Mock(side_effect=error)
    request = ToolCallRequest(tool_call=_call("file"), tool=None, state={}, runtime=Runtime(context={}))
    with pytest.raises(RuntimeError) as failure:
        stack.visible.wrap_tool_call(request, lambda req: stack.raw.wrap_tool_call(req, tool))
    assert failure.value is error
    tool.assert_called_once_with(request)


def test_trace_serialization_error_preserves_result(tmp_path, monkeypatch):
    from kleene import JsonlTraceSink

    def error(*_):
        raise TypeError("private metadata")

    async def exercise():
        stack = _Stack(trace_path=tmp_path)
        ctx = await stack.start("trace")
        monkeypatch.setattr(JsonlTraceSink, "write_tool_raw", error)
        await stack.turn(ctx, "retained")
        await stack.stop(ctx)
        report = stack.collector.verify("trace")
        assert report.verdict == Verdict.UNKNOWN
        assert "TRACE_IO_ERROR" in {f.code for f in report.findings}
        assert report.stats["tool_raw"] == report.stats["tool_visible"] == 1

    asyncio.run(exercise())


def test_auto_report_language_is_stable_within_run_only(tmp_path: Path, monkeypatch) -> None:
    async def exercise():
        stack = _Stack(trace_path=tmp_path, report_language="auto")
        monkeypatch.setenv("TZ", "Asia/Shanghai")
        first = await stack.start("first")
        await stack.turn(first, "private")
        await stack.stop(first)
        [original] = tmp_path.glob("*.report.txt")
        assert "已记录" in original.read_text(encoding="utf-8")

        # Later runs can pick a new language. A delayed event still belongs
        # to its original report, even after the host setting has changed.
        monkeypatch.setenv("TZ", "Europe/London")
        second = await stack.start("second")
        await stack.turn(second, "private", tamper=True)
        await stack.stop(second)
        [other] = set(tmp_path.glob("*.report.txt")) - {original}
        english = other.read_text(encoding="utf-8")
        assert "First confirmed discrepancy" in english and "Next" in english
        await stack.compaction.on_context_compacted(APP, first[EXTENSION_TASK_STORE_KEY], COMPACTION)
        chinese = original.read_text(encoding="utf-8")
        assert "UNKNOWN" in chinese and "上下文压缩" in chinese and "Next" not in chinese
        assert other.read_text(encoding="utf-8") == english
        for path in tmp_path.iterdir():
            content = path.read_text(encoding="utf-8")
            assert "Asia/Shanghai" not in content and "Europe/London" not in content

    asyncio.run(exercise())


def test_auto_report_in_log_uses_ui_for_multilingual_zone(monkeypatch, caplog) -> None:
    from kleene import language

    async def exercise():
        stack = _Stack(report_language="auto")
        context = await stack.start("log")
        await stack.turn(context, "never-log-args", tamper=True)
        await stack.stop(context)
        assert "下一步" in caplog.text and "never-log-args" not in caplog.text

    monkeypatch.setenv("TZ", "Asia/Singapore")
    monkeypatch.setattr(language, "_user_language", lambda: "zh_CN")
    asyncio.run(exercise())


def test_live_alerts_before_task_stop_are_isolated_and_advisory(tmp_path, caplog):
    async def run():
        stack = _Stack(trace_path=tmp_path, live_alerts={"repeat": 3}, report_language="zh")
        messages = {}
        contexts = {}
        for name in ("first", "second"):
            contexts[name] = await stack.start(name)
            messages[name] = []
        for n in range(2):
            for name in contexts:
                call = _call("private-argument", f"id{n}")
                result = await stack.tool(contexts[name], call)
                messages[name].extend([AIMessage("", tool_calls=[call]), result])
        assert "REPEAT_LOOP" not in caplog.text
        call = _call("private-argument", "last")
        result = await stack.tool(contexts["first"], call)
        messages["first"].extend([AIMessage("", tool_calls=[call]), result])
        assert caplog.text.count("REPEAT_LOOP") == 1 and "private-argument" not in caplog.text
        assert not list(tmp_path.glob("*.report.txt"))
        for name in contexts:
            await stack.model(contexts[name], messages[name])
            await stack.stop(contexts[name])
            assert stack.collector.verify(name).verdict == Verdict.PASS
        assert len(list(tmp_path.glob("*.report.txt"))) == 2

    asyncio.run(run())


@pytest.mark.parametrize("when", ["early", "late", "absent", "unrelated", "tamper", "duplicate"])
@pytest.mark.skipif(not hasattr(COMPACTION, "task_id"), reason="Host does not emit task-bound compaction events")
def test_summary_callbacks_join_only_a_unique_state_boundary(tmp_path, when):
    from deerflow_extension_api import canonical_hash

    async def run():
        s = _Stack(trace_path=tmp_path, observe_compaction=True, report_language="en")
        ctx = await s.start("compact")
        placements = s.contributor.contribute_middlewares(APP, AgentBuildContext(scope=AgentScope.LEAD))
        observe = next(p.middleware for p in placements if p.placement == Placement.STANDARD)
        store = ctx[EXTENSION_TASK_STORE_KEY]
        messages = [HumanMessage("private earlier"), AIMessage("private reply"), HumanMessage("keep me")]
        before = {"messages": messages}
        snapshot = list(messages)
        runtime = Runtime(context=ctx)
        assert await observe.abefore_model(before, runtime) is None
        assert before == {"messages": snapshot}
        event = CompactionEvent(
            "summarization",
            "2",
            tuple(canonical_hash(m.content) for m in messages[:2]),
            canonical_hash("unrelated" if when == "unrelated" else "private summary"),
            2,
            1,
            task_id="compact",
            run_id="compact",
            thread_id="thread",
        )

        async def notify():
            await s.compaction.on_context_compacted(APP, store, event)

        if when in ("early", "tamper", "unrelated"):
            await notify()
        kept = [HumanMessage("tampered")] if when == "tamper" else messages[2:]
        after = {"messages": kept, "summary_text": "private summary"}
        req = ModelRequest(model=FakeListChatModel(responses=["ok"]), messages=kept, runtime=runtime, state=after)
        response = ModelResponse(result=[AIMessage(content="done")])
        assert s.physical.wrap_model_call(req, lambda r: response) is response
        await s.stop(ctx)
        if when in ("late", "duplicate"):
            assert s.collector.verify("compact").verdict == Verdict.UNKNOWN
            await notify()
            if when == "duplicate":
                await notify()
        [path] = tmp_path.glob("*.jsonl")
        assert "private" not in path.read_text(encoding="utf8")
        b = read_jsonl(path)
        assert b == s.collector.bundle_for("compact")
        verdict = KleeneVerifier().verify(b).verdict
        assert verdict == ("PASS" if when in ("early", "late") else "UNKNOWN")
        assert path.with_suffix(".report.txt").read_text(encoding="utf8").startswith(verdict.value)

    asyncio.run(run())


def test_async_sdk_and_final_usage_flow_into_trace_and_report(tmp_path, caplog):
    import json

    from kleene import sdk_request_hook

    async def run():
        stack = _Stack(trace_path=tmp_path, live_alerts={"input_budget": 8}, report_language="zh", require_sdk=True)
        ctx = await stack.start("sdk")
        call = _call("alpha")
        msg = await stack.tool(ctx, call)
        request = ModelRequest(
            model=FakeListChatModel(responses=["ok"]),
            messages=[AIMessage("", tool_calls=[call]), msg],
            runtime=Runtime(context=ctx),
        )
        response = ModelResponse(
            result=[
                AIMessage(
                    "reply",
                    usage_metadata={
                        "input_tokens": 10,
                        "output_tokens": 2,
                        "total_tokens": 12,
                        "input_token_details": {"cache_read": 5},
                    },
                )
            ]
        )
        hook = sdk_request_hook("openai-responses", asynchronous=True)

        async def send(req):
            assert req is request
            payload = {
                "input": [
                    {
                        "type": "function_call",
                        "call_id": "shared",
                        "name": "read",
                        "arguments": json.dumps({"path": "alpha"}),
                    },
                    {"type": "function_call_output", "call_id": "shared", "output": "changed-private"},
                ]
            }
            await hook(Mock(content=json.dumps(payload).encode()))
            assert "SDK_RESULT_DRIFT" in caplog.text
            return response

        assert await stack.physical.awrap_model_call(request, send) is response
        assert "INPUT_BUDGET" in caplog.text
        assert "changed-private" not in caplog.text
        await stack.stop(ctx)
        assert stack.collector.verify("sdk").verdict == Verdict.FAIL
        [trace] = tmp_path.glob("*.jsonl")
        b = read_jsonl(trace)
        assert b == stack.collector.bundle_for("sdk")
        assert len(b.sdk_requests) == len(b.token_usage) == 1
        assert b.token_usage[0].cache_read_tokens == 5
        assert "changed-private" not in trace.read_text(encoding="utf-8")
        text = trace.with_suffix(".report.txt").read_text(encoding="utf-8")
        assert "SDK_RESULT_DRIFT" in text and "输入 10" in text and "缓存读取 5" in text

    asyncio.run(run())


@pytest.mark.parametrize("config", [{"repeat": True}, {"input_budget": 0}, {"invalid_key": 2}, "yes"])
def test_invalid_live_config(config):
    with pytest.raises(ValueError, match="live_alerts"):
        _Stack(live_alerts=config)


@pytest.mark.parametrize(
    "mode", ["full", "unrelated", "missing", "duplicated", "disabled", "swapped", "conflict", "missing_state"]
)
def test_unscoped_compaction_cannot_be_assigned_by_arrival_time(mode, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from kleene import diagnose

    import deerflow_extension_kleene.adapter as adapter

    monkeypatch.setattr(adapter, "_UNSCOPED_COMPACTION", True, raising=False)

    async def run():
        enabled = mode != "disabled"
        s = _Stack(
            trace_path=tmp_path, report_language="en", observe_compaction=enabled, require_summary_inputs=enabled
        )
        # v2.2.0 uses private extension storage, without a host-seeded TaskInfo.
        store = ExtensionData("job")
        info = TaskInfo("job", "job", "t", "lead")
        await s.collector.on_task_start(APP, store, info)
        runtime = Runtime(context={EXTENSION_TASK_STORE_KEY: store})
        msgs = [HumanMessage("old"), AIMessage("answer"), HumanMessage("keep")]
        if enabled:
            placements = s.contributor.contribute_middlewares(APP, AgentBuildContext(scope=AgentScope.LEAD))
            pre = next(p.middleware for p in placements if p.placement == Placement.STANDARD)
            pre.before_model({"messages": msgs}, runtime)
        req = api.SystemModelRequest(messages="<new_messages>\nHuman: old\nAI: answer\n</new_messages>")
        result = api.SystemModelResult(response=AIMessage(content="foreign" if mode == "unrelated" else "short"))
        if enabled and mode != "missing":
            for _ in range(2 if mode == "duplicated" else 1):
                await s.compaction.on_system_model_call(APP, store, api.SystemOperationKind.SUMMARIZATION, req, result)
        detached = SimpleNamespace(
            transform_kind="summarization",
            transform_version="2",
            source_content_hashes=(),
            output_content_hash="f" * 64,
            compacted_message_count=0,
            kept_message_count=0,
        )
        await s.compaction.on_context_compacted(APP, ExtensionData("detached"), detached)
        retained = [HumanMessage("wrong")] if mode == "swapped" else msgs[2:]
        state = {"messages": retained, "summary_text": "short"}
        if mode == "conflict":
            state["messages"] = msgs
        if mode == "missing_state":
            del state["summary_text"]
        request = ModelRequest(
            model=FakeListChatModel(responses=["ok"]), messages=retained, state=state, runtime=runtime
        )
        s.physical.wrap_model_call(request, lambda _: ModelResponse(result=[AIMessage(content="done")]))
        await s.collector.on_task_stop(APP, store, info, TaskOutcome.COMPLETED)
        [path] = tmp_path.glob("*.jsonl")
        b = read_jsonl(path)
        assert b == s.collector.bundle_for("job")
        d = diagnose(b)
        assert d["verdict"] == ("PASS" if mode == "full" else "UNKNOWN")
        # A second check can still return UNKNOWN after a spurious join.
        # Do not count that join as an independently observed summary input.
        assert len(b.compactions) == d["continuity"]["summary_inputs_observed"] == int(mode == "full")
        assert '"old"' not in path.read_text(encoding="utf8")
        assert store.get(TaskInfo) is None

    asyncio.run(run())


def test_unseeded_store_prevents_child_evidence_mixing():
    async def run():
        s = _Stack()
        parent = await s.start("job")
        ci = TaskInfo("child", "job", "thread", "subagent", parent_task_id="job")
        store = ExtensionData("delegation")
        await s.collector.on_task_start(APP, store, ci)
        phases = s.contributor.contribute_middlewares(APP, AgentBuildContext(scope=AgentScope.SUBAGENT))
        physical = next(p.middleware for p in phases if p.placement == Placement.MODEL_PHYSICAL)
        model_req = ModelRequest(
            model=FakeListChatModel(responses=["ok"]),
            messages=[HumanMessage("hi")],
            runtime=Runtime(context={EXTENSION_TASK_STORE_KEY: store}),
        )
        physical.wrap_model_call(model_req, lambda _: ModelResponse(result=[AIMessage(content="ok")]))
        await s.collector.on_task_stop(APP, store, ci, TaskOutcome.COMPLETED)
        await s.stop(parent)
        bundle = s.collector.bundle_for("job")
        assert len(bundle.children[0].evidence.model_physical) == 1
        assert not bundle.model_physical
        assert store.get(TaskInfo) is None

    asyncio.run(run())


@pytest.mark.parametrize(
    "mode", ["complete", "partial", "duplicate", "missed", "unknown_format", "unrelated", "limited"]
)
@pytest.mark.skipif(not hasattr(COMPACTION, "task_id"), reason="Host does not emit task-bound compaction events")
def test_summary_call_is_independent_and_only_joined_when_exact(tmp_path, mode):
    from deerflow_extension_api import SystemModelRequest, SystemModelResult, SystemOperationKind, canonical_hash
    from kleene import diagnose

    async def run():
        s = _Stack(trace_path=tmp_path, observe_compaction=True, require_summary_inputs=True)
        ctx = await s.start("check")
        phases = s.contributor.contribute_middlewares(APP, AgentBuildContext(scope=AgentScope.LEAD))
        hook = next(p.middleware for p in phases if p.placement == Placement.STANDARD)
        store = ctx[EXTENSION_TASK_STORE_KEY]
        runtime = Runtime(context=ctx)
        msgs = [HumanMessage("private <&>"), AIMessage("accepted"), HumanMessage("keep")]
        hook.before_model({"messages": msgs}, runtime)
        prompt = "<new_messages>\nHuman: private &lt;&amp;&gt;\nAI: accepted\n</new_messages>"
        if mode == "partial":
            prompt = prompt.replace("AI: accepted\n", "")
        if mode == "unknown_format":
            prompt = "truncated"
        request = SystemModelRequest(messages=prompt)
        reply = AIMessage(
            content="other" if mode == "unrelated" else "new",
            response_metadata={"finish_reason": "length" if mode == "limited" else "stop"},
        )
        if mode != "missed":
            for _ in range(2 if mode == "duplicate" else 1):
                await s.compaction.on_system_model_call(
                    APP, store, SystemOperationKind.SUMMARIZATION, request, SystemModelResult(response=reply)
                )
        event = CompactionEvent(
            "summarization",
            "2",
            tuple(canonical_hash(m.content) for m in msgs[:-1]),
            canonical_hash("new"),
            2,
            1,
            task_id="check",
            run_id="check",
            thread_id="thread",
        )
        await s.compaction.on_context_compacted(APP, store, event)
        state = {"messages": msgs[-1:], "summary_text": "new"}
        req = ModelRequest(
            model=FakeListChatModel(responses=["ok"]), messages=state["messages"], state=state, runtime=runtime
        )
        s.physical.wrap_model_call(req, lambda _: ModelResponse(result=[AIMessage(content="done")]))
        await s.stop(ctx)
        [file] = tmp_path.glob("*.jsonl")
        assert "private" not in file.read_text(encoding="utf8")
        b = read_jsonl(file)
        assert b == s.collector.bundle_for("check")
        result = diagnose(b)
        assert result["continuity"]["summary_inputs_observed"] == int(mode == "complete")
        assert result["verdict"] == ("PASS" if mode == "complete" else "UNKNOWN")

    asyncio.run(run())


@pytest.mark.parametrize(
    "mode", ["ok", "swap", "in_child", "failed", "late", "missing", "stamp", "unstamped", "delayed_stop"]
)
def test_forked_delegations_are_checked_on_both_sides(mode, tmp_path):
    from deerflow.tools.builtins.task_tool import _task_result_command
    from kleene import diagnose

    async def run():
        s = _Stack(trace_path=tmp_path, report_language="zh")
        ctx = await s.start("lead")

        async def one(name):
            cid = "call-" + name
            info = TaskInfo(
                "child-" + name, "lead", "thread", "subagent", parent_task_id="lead", agent_name="shared-worker"
            )
            store = ExtensionData(cid)
            if hasattr(info, "stop"):
                store.set(info)
            await s.collector.on_task_start(APP, store, info)
            placements = s.contributor.contribute_middlewares(
                APP, AgentBuildContext(scope=AgentScope.SUBAGENT, agent_name="shared-worker")
            )
            by_stage = {p.placement: p.middleware for p in placements}
            assert all(p.scope == AgentScope.SUBAGENT for p in placements)
            local_ctx = {EXTENSION_TASK_STORE_KEY: store}
            child = object.__new__(_Stack)
            child.visible = by_stage[Placement.TOOL_VISIBLE]
            child.raw = by_stage[Placement.TOOL_RAW]
            child.logical = by_stage[Placement.MODEL_LOGICAL]
            child.physical = by_stage[Placement.MODEL_PHYSICAL]
            await child.turn(local_ctx, "inner-private-" + name, tamper=mode == "in_child" and name == "b")
            status = "failed" if mode == "failed" and name == "b" else "completed"
            value = "reply-private-" + name
            if mode != "missing":
                state = {"messages": [AIMessage(content=value)]}
                assert await by_stage[Placement.STANDARD].aafter_agent(state, Runtime(context=local_ctx)) is None
                assert state["messages"][0].content == value

            async def stop():
                await s.collector.on_task_stop(
                    APP,
                    store,
                    replace(info, stop=api.TaskStopDetail(status)) if hasattr(info, "stop") else info,
                    TaskOutcome.FAILED if status == "failed" else TaskOutcome.COMPLETED,
                )

            if mode != "delayed_stop":
                await stop()
            if name == "a":
                await asyncio.sleep(0.01)
            if mode == "swap":
                value = "reply-private-" + ("b" if name == "a" else "a")
            cmd = _task_result_command(
                tool_call_id=cid,
                status=("polling_timed_out" if mode == "late" else status),
                result=value if status == "completed" else None,
                error="private-error" if status == "failed" else None,
                usage={"input_tokens": 50, "output_tokens": 20, "total_tokens": 70},
            )
            result = cmd.update["messages"][0]
            if mode == "stamp":
                result.additional_kwargs["subagent_result_sha256"] = "0" * 64
            if mode == "unstamped":
                result.additional_kwargs.pop("subagent_result_sha256", None)
            call = {"id": cid, "name": "task", "args": {"text": name}, "type": "tool_call"}
            await s.tool(ctx, call, result=cmd)
            return call, result, stop

        # Child callbacks do not inherit the parent ContextVar in all hosts.
        rows = await asyncio.gather(*(asyncio.create_task(one(name), context=Context()) for name in "ab"))
        await s.model(ctx, [AIMessage(content="", tool_calls=[r[0] for r in rows]), rows[1][1], rows[0][1]])
        await s.stop(ctx)
        if mode == "delayed_stop":
            assert s.collector.verify("lead").verdict == Verdict.UNKNOWN
            for row in rows:
                await row[2]()
        [path] = tmp_path.glob("*.jsonl")
        b = read_jsonl(path)
        assert b == s.collector.bundle_for("lead")
        assert "private" not in path.read_text(encoding="utf8")
        assert len(b.tool_raw) == 2 and len(b.children) == len(b.returns) == 2
        assert all(len(c.evidence.tool_raw) == 1 for c in b.children)
        d = diagnose(b, lang="zh")
        report = path.with_suffix(".report.txt").read_text(encoding="utf8")
        assert report.startswith(d["verdict"])
        assert "child-a" in report and "child-b" in report
        if mode in ("swap", "in_child", "stamp"):
            assert d["verdict"] == "FAIL"
            code = {
                "swap": "CHILD_RESULT_DRIFT",
                "in_child": "REQUEST_TOOL_RESULT_DRIFT",
                "stamp": "RETURN_METADATA_DRIFT",
            }[mode]
            assert d["first_failure"]["code"] == code
        elif mode in ("late", "missing", "unstamped"):
            assert d["verdict"] == "UNKNOWN"
        else:
            assert d["verdict"] == "PASS"
            assert sum(row["input_tokens"] for row in d["children"]) == 100
            if mode == "failed":
                assert "失败" in report

    asyncio.run(run())
