# Copyright (c) 2026 LingYi-Liang
# SPDX-License-Identifier: MIT

"""Exercise the async observer chain with real LangChain requests and LangGraph runtimes."""

from __future__ import annotations

import asyncio
from contextvars import Context
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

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
        stack = _Stack(trace_path=tmp_path / "traces")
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
                event = replace(COMPACTION, thread_id="thread-a", run_id="a")
                await stack.compaction.on_context_compacted(APP, ExtensionData("event"), event)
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
        stack = _Stack()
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
        await stack.compaction.on_context_compacted(
            APP, ExtensionData("event"), replace(COMPACTION, task_id="task-one")
        )
        await stack.compaction.on_context_compacted(APP, ExtensionData("event"), replace(COMPACTION, thread_id="two"))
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
