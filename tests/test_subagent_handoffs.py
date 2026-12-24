# Copyright (c) 2026 LingYi-Liang
# SPDX-License-Identifier: MIT

"""Exercise the public task lifecycle with DeerFlow's actual result producers."""

import asyncio
from contextvars import Context

import deerflow_extension_api as api
import pytest
from deerflow.subagents.executor import _extract_final_result
from deerflow.tools.builtins.task_tool import _task_result_command
from kleene import KleeneVerifier, Verdict, read_jsonl
from kleene.schema import MAX_TASK_DEPTH
from langchain.agents.middleware.types import ModelRequest, ModelResponse, ToolCallRequest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.prebuilt import ToolRuntime
from langgraph.runtime import Runtime

from deerflow_extension_kleene import DeerFlowKleeneCollector, KleeneMiddlewareContributor

APP = api.ExtensionData("app")


class _Agent:
    """One task store with a real contributed stack, including the terminal state hook."""

    def __init__(self, collector, info, scope_id):
        self.collector = collector
        self.info = info
        self.store = api.ExtensionData(scope_id)
        self.context = {api.EXTENSION_TASK_STORE_KEY: self.store}
        self.history = []

    async def start(self):
        if hasattr(self.info, "stop"):
            self.store.set(self.info)
        await self.collector.on_task_start(APP, self.store, self.info)
        scope = api.AgentScope.LEAD if self.info.kind == "lead" else api.AgentScope.SUBAGENT
        hooks = KleeneMiddlewareContributor(self.collector).contribute_middlewares(
            APP, api.AgentBuildContext(scope=scope)
        )
        self.hooks = {h.placement: h.middleware for h in hooks}
        return self

    async def child(self, task_id, call_id, **overrides):
        identity = dict(run_id=self.info.run_id, thread_id=self.info.thread_id, parent_task_id=self.info.task_id)
        info = api.TaskInfo(task_id=task_id, kind="subagent", agent_name="worker", **(identity | overrides))
        # Notifications may run outside the dispatching task's context.
        return await asyncio.create_task(_Agent(self.collector, info, call_id).start(), context=Context())

    async def stop(self):
        await self.collector.on_task_stop(APP, self.store, self.info, api.TaskOutcome.COMPLETED)

    def model(self, *messages):
        req = ModelRequest(
            model=FakeListChatModel(responses=["ok"]),
            messages=list(messages),
            runtime=Runtime(context=self.context),
        )
        physical = self.hooks[api.Placement.MODEL_PHYSICAL]
        self.hooks[api.Placement.MODEL_LOGICAL].wrap_model_call(
            req, lambda r: physical.wrap_model_call(r, lambda _: ModelResponse(result=[AIMessage("ok")]))
        )

    def tool(self, call, handler, implementation=None):
        runtime = ToolRuntime(
            state={}, context=self.context, config={}, stream_writer=lambda _: None, tool_call_id=call["id"], store=None
        )
        req = ToolCallRequest(tool_call=call, tool=implementation, state={}, runtime=runtime)
        raw = self.hooks[api.Placement.TOOL_RAW]
        return self.hooks[api.Placement.TOOL_VISIBLE].wrap_tool_call(req, lambda r: raw.wrap_tool_call(r, handler))

    def terminal(self, messages):
        state = {"messages": messages}
        self.hooks[api.Placement.STANDARD].after_agent(state, Runtime(context=self.context))
        return _extract_final_result(state, trace_id="test", name="worker", return_direct_tools={"summarize"})

    def receive(self, call_id, result):
        call = dict(id=call_id, name="task", args={"name": "worker"}, type="tool_call")
        cmd = _task_result_command(tool_call_id=call_id, status="completed", result=result)
        assert self.tool(call, lambda _: cmd) is cmd
        self.history.extend([AIMessage(content="", tool_calls=[call]), cmd.update["messages"][0]])
        self.model(*self.history)


async def _lead(collector, run="run", thread="thread"):
    return await _Agent(collector, api.TaskInfo(run, run, thread, "lead"), run).start()


def _verify_trace(tmp_path, collector):
    [path] = tmp_path.glob("*.jsonl")
    bundle = read_jsonl(path)
    assert bundle == collector.bundle_for("run")
    return KleeneVerifier().verify(bundle)


@pytest.mark.parametrize(
    "content,delivered,expected",
    [
        ([{"type": "text", "text": "private-one"}], None, Verdict.PASS),
        ([{"type": "text", "text": "private-one"}], "substituted", Verdict.FAIL),
        ([{"text": "private-one"}], None, Verdict.PASS),
        ([{"text": "private-one"}], "substituted", Verdict.FAIL),
        ([{"type": "output_text", "text": "one"}, {"text": ""}, {"text": "two"}], None, Verdict.PASS),
        ([{"text": "one"}, {"text": "two"}], "onetwo", Verdict.FAIL),
        ([{"text": "one"}, {"text": 42}], None, Verdict.UNKNOWN),
        ([{"text": ""}], None, Verdict.UNKNOWN),
        (["one", {"type": "text", "text": "two"}], None, Verdict.PASS),
        ([{"type": "text", "text": "one"}, {"type": "text", "text": "two"}], "onetwo", Verdict.FAIL),
        ([{"type": "text", "text": "ok"}, {"type": "image", "url": "private"}], None, Verdict.UNKNOWN),
        ([{"type": "text", "text": ""}], None, Verdict.UNKNOWN),
    ],
)
def test_child_text_projection(tmp_path, content, delivered, expected):
    async def run():
        lead = await _lead(DeerFlowKleeneCollector(trace_path=tmp_path))
        worker = await lead.child("worker", "call")
        worker.model(HumanMessage("work"))
        final = AIMessage(content=content)
        text = worker.terminal([final])
        assert final.content == content
        await worker.stop()
        lead.receive("call", delivered or text)
        await lead.stop()
        report = _verify_trace(tmp_path, lead.collector)
        assert report.verdict == expected
        if expected == Verdict.FAIL:
            assert report.first_failure.code == "CHILD_RESULT_DRIFT"
        elif expected == Verdict.UNKNOWN:
            assert report.children[0]["issue"] == "CHILD_OUTPUT_UNOBSERVED"
        assert "private" not in next(tmp_path.glob("*.jsonl")).read_text(encoding="utf-8")

    asyncio.run(run())


@tool(return_direct=True)
def summarize(item: str) -> str:
    """Produce a terminal artifact."""
    return "artifact-" + item


@pytest.mark.parametrize(
    "mode,expected,issue",
    [
        ("complete", Verdict.PASS, None),
        ("blocks", Verdict.PASS, None),
        ("typeless", Verdict.PASS, None),
        ("typeless-wrong-return", Verdict.FAIL, "CHILD_RESULT_DRIFT"),
        ("tamper", Verdict.FAIL, "DIRECT_RESULT_DRIFT"),
        ("tamper-block", Verdict.FAIL, "DIRECT_RESULT_DRIFT"),
        ("changed-shape", Verdict.FAIL, "DIRECT_RESULT_DRIFT"),
        ("wrong-return", Verdict.FAIL, "CHILD_RESULT_DRIFT"),
        ("incomplete", Verdict.UNKNOWN, "CHILD_OUTPUT_UNOBSERVED"),
        ("missing-terminal", Verdict.UNKNOWN, "CHILD_OUTPUT_UNOBSERVED"),
        ("duplicate", Verdict.UNKNOWN, "CHILD_OUTPUT_UNOBSERVED"),
        ("non-direct", Verdict.UNKNOWN, "CHILD_OUTPUT_UNOBSERVED"),
        ("already-consumed", Verdict.UNKNOWN, "CHILD_OUTPUT_UNOBSERVED"),
        ("unsupported", Verdict.UNKNOWN, "CHILD_OUTPUT_UNOBSERVED"),
    ],
)
def test_terminal_direct_batch(tmp_path, mode, expected, issue):
    """Regression for DeerFlow #6083. The last assistant text is not the direct result."""

    async def run():
        lead = await _lead(DeerFlowKleeneCollector(trace_path=tmp_path))
        worker = await lead.child("worker", "dispatch")
        worker.model(HumanMessage("Summarize."))
        calls = [dict(name="summarize", id=item, args={"item": item}, type="tool_call") for item in "AB"]
        messages = [AIMessage(content="preparing", tool_calls=calls)]

        def execute(req):
            result = summarize.invoke(req.tool_call)
            if mode in ("typeless", "typeless-wrong-return"):
                return result.model_copy(update={"content": [{"text": result.content}]})
            if mode in ("blocks", "tamper-block"):
                return result.model_copy(update={"content": [{"type": "text", "text": result.content}]})
            if mode == "unsupported" and req.tool_call["id"] == "A":
                return result.model_copy(update={"content": [{"type": "image", "url": "private"}]})
            return result

        # Call order differs from completion order.
        for call in reversed(calls):
            implementation = None if mode == "non-direct" and call["id"] == "A" else summarize
            messages.append(worker.tool(call, execute, implementation))
        if mode == "incomplete":
            messages.pop()
        elif mode == "duplicate":
            messages.append(messages[-1])
        elif mode == "already-consumed":
            worker.model(*messages)
        elif mode in ("tamper", "tamper-block", "changed-shape"):
            replacement = {
                "tamper": "wrong",
                "tamper-block": [{"type": "text", "text": "wrong"}],
                "changed-shape": [{"type": "image", "url": "private"}],
            }
            messages[-1] = messages[-1].model_copy(update={"content": replacement[mode]})
        text = "artifact-A\n\nartifact-B" if mode == "missing-terminal" else worker.terminal(messages)
        await worker.stop()
        if mode in ("complete", "blocks", "typeless", "wrong-return", "typeless-wrong-return"):
            assert text == "artifact-A\n\nartifact-B"
        lead.receive("dispatch", "preparing" if mode.endswith("wrong-return") else text)
        await lead.stop()
        report = _verify_trace(tmp_path, lead.collector)
        assert report.verdict == expected
        if issue:
            assert issue in {f.code for f in report.findings}
        deliveries = lead.collector.bundle_for("run").children[0].evidence.direct
        complete = expected != Verdict.UNKNOWN or mode == "unsupported"
        assert [d.call_id for d in deliveries] == (["A", "B"] if complete else [])

    asyncio.run(run())


@pytest.mark.parametrize("mode", ["clean", "wrong", "late", "late-wrong", "ambiguous"])
def test_nested_handoffs_keep_one_trace(tmp_path, mode):
    async def run():
        collector = DeerFlowKleeneCollector(trace_path=tmp_path, report_language="en")
        lead = await _lead(collector)
        worker = await lead.child("worker", "shared")
        if mode == "ambiguous":
            await lead.child("worker", "other")
        leaf = await worker.child("leaf", "shared")
        leaf.model(HumanMessage("inner"))
        answer = leaf.terminal([AIMessage("private-answer")])
        if not mode.startswith("late"):
            await leaf.stop()
        worker.receive("shared", "wrong" if "wrong" in mode else answer)
        result = worker.terminal([AIMessage("outer")])
        await worker.stop()
        lead.receive("shared", result)
        await lead.stop()
        if mode.startswith("late"):
            assert collector.verify("run").verdict == Verdict.UNKNOWN
            await leaf.stop()
        report = _verify_trace(tmp_path, collector)
        [summary] = tmp_path.glob("*.report.txt")
        assert summary.read_text(encoding="utf-8").startswith(report.verdict.value)
        if mode == "ambiguous":
            assert report.verdict == Verdict.UNKNOWN
            assert not any(row["children"] for row in report.children)
            return
        [parent] = report.children
        [child] = parent["children"]
        assert child["task_id"] == "leaf" and parent["handoff"] == "PASS"
        if "wrong" in mode:
            assert report.verdict == Verdict.FAIL
            assert report.first_failure.code == "CHILD_RESULT_DRIFT"
            assert report.first_failure.details["task_path"] == "1.1"
        else:
            assert report.verdict == Verdict.PASS

    asyncio.run(run())


def test_parent_ownership_is_local_to_run_and_thread(tmp_path):
    async def run():
        collector = DeerFlowKleeneCollector(trace_path=tmp_path)
        leads = [await _lead(collector, run, thread) for run, thread in [("r", "t"), ("r", "u"), ("s", "t")]]

        async def complete(lead):
            worker = await lead.child("worker", "outer")
            leaf = await worker.child("leaf", "inner")
            leaf.model(HumanMessage("work"))
            answer = leaf.terminal([AIMessage(lead.info.thread_id + lead.info.run_id)])
            await leaf.stop()
            worker.receive("inner", "changed" if answer == "ur" else answer)
            await asyncio.sleep(0)
            result = worker.terminal([AIMessage("ok")])
            await worker.stop()
            lead.receive("outer", result)
            await lead.stop()

        await asyncio.gather(*(complete(lead) for lead in leads))
        assert len(list(tmp_path.glob("*.jsonl"))) == len(leads)
        for lead in leads:
            report = collector.verify(lead.info.run_id, thread_id=lead.info.thread_id)
            assert report.verdict == (Verdict.FAIL if lead.info.thread_id == "u" else Verdict.PASS)
            assert report.children[0]["children"][0]["task_id"] == "leaf"

    asyncio.run(run())


@pytest.mark.parametrize("swapped", [False, True])
def test_sibling_workers_can_reuse_the_same_dispatch_id(tmp_path, swapped):
    async def run():
        lead = await _lead(DeerFlowKleeneCollector(trace_path=tmp_path))
        left, right = await asyncio.gather(lead.child("left", "a"), lead.child("right", "b"))
        a, b = await asyncio.gather(left.child("leaf-a", "same"), right.child("leaf-b", "same"))
        for leaf in (b, a):
            leaf.model(HumanMessage("work"))
            leaf.terminal([AIMessage(leaf.info.task_id)])
            await leaf.stop()
        for worker, own, other, call in ((left, a, b, "a"), (right, b, a, "b")):
            worker.receive("same", (other if swapped else own).info.task_id)
            answer = worker.terminal([AIMessage("ok")])
            await worker.stop()
            lead.receive(call, answer)
        await lead.stop()
        report = _verify_trace(tmp_path, lead.collector)
        assert report.verdict == (Verdict.FAIL if swapped else Verdict.PASS), report.findings
        drift = [f.details["child_task"] for f in report.findings if f.code == "CHILD_RESULT_DRIFT"]
        assert sorted(drift) == (["leaf-a", "leaf-b"] if swapped else [])

    asyncio.run(run())


def test_nested_trace_depth_limit_preserves_readable_evidence(tmp_path):
    async def run():
        lead = await _lead(DeerFlowKleeneCollector(trace_path=tmp_path))
        parent = lead
        for i in range(MAX_TASK_DEPTH + 1):
            parent = await parent.child(f"task-{i}", f"call-{i}")
        parent.model(HumanMessage("beyond depth limit"))
        await lead.stop()
        report = _verify_trace(tmp_path, lead.collector)
        assert report.verdict == Verdict.UNKNOWN
        assert "SUBAGENT_UNSUPPORTED" in {f.code for f in report.findings}
        assert len(list(lead.collector.bundle_for("run").walk())) == MAX_TASK_DEPTH + 1

    asyncio.run(run())


def test_child_start_after_lead_stop_leaves_trace_and_report_unchanged(tmp_path):
    async def run():
        collector = DeerFlowKleeneCollector(trace_path=tmp_path, report_language="en")
        lead = await _lead(collector)
        lead.model(HumanMessage("work"))
        await lead.stop()
        [trace] = tmp_path.glob("*.jsonl")
        report = trace.with_suffix(".report.txt")
        before = {trace: trace.read_bytes(), report: report.read_bytes()}
        late = await lead.child("late", "dispatch")
        late.model(HumanMessage("late"))
        await late.stop()
        assert {path: path.read_bytes() for path in tmp_path.iterdir()} == before
        assert _verify_trace(tmp_path, collector).verdict == Verdict.PASS

    asyncio.run(run())


@pytest.mark.parametrize("reason", ["parent-stopped", "self-parent"])
def test_invalid_child_start_keeps_the_original_handoff(tmp_path, reason):
    async def run():
        collector = DeerFlowKleeneCollector(trace_path=tmp_path)
        lead = await _lead(collector)
        worker = await lead.child("worker", "dispatch")
        worker.model(HumanMessage("work"))
        answer = worker.terminal([AIMessage("done")])
        if reason == "parent-stopped":
            await worker.stop()
        rejected = await worker.child("late" if reason == "parent-stopped" else "worker", "nested")
        rejected.model(HumanMessage("unowned"))
        await rejected.stop()
        if reason == "self-parent":
            await worker.stop()
        lead.receive("dispatch", answer)
        await lead.stop()
        report = _verify_trace(tmp_path, collector)
        assert report.verdict == Verdict.UNKNOWN
        assert [finding.code for finding in report.findings] == ["SUBAGENT_UNSUPPORTED"]
        [child] = report.children
        assert child["handoff"] == "PASS" and child["requests"] == 1
        assert not child["children"]

    asyncio.run(run())


def test_orphan_never_uses_another_runs_parent_or_writes_a_trace(tmp_path):
    async def run():
        collector = DeerFlowKleeneCollector(trace_path=tmp_path)
        lead = await _lead(collector)
        lead.model(HumanMessage("lead"))
        for different in (dict(run_id="other"), dict(thread_id="other")):
            orphan = await lead.child("orphan", "call", **different)
            orphan.model(HumanMessage("private"))
            await orphan.stop()
        before = collector.verify("run")
        assert before.verdict == Verdict.PASS, before.findings
        orphan = await lead.child("orphan", "call", parent_task_id="missing")
        orphan.model(HumanMessage("private"))
        await orphan.stop()
        await lead.stop()
        report = _verify_trace(tmp_path, collector)
        assert report.verdict == Verdict.UNKNOWN
        assert not report.children
        assert not collector._end_embedded_turn(complete=True)

    asyncio.run(run())


def test_unidentified_child_does_not_evict_or_publish():
    async def run():
        collector = DeerFlowKleeneCollector()
        for i in range(collector.MAX_RECENT_RUNS):
            completed = await _lead(collector, str(i))
            await completed.stop()
        # Deliberately omit both lifecycle notification and task identity.
        hooks = KleeneMiddlewareContributor(collector).contribute_middlewares(
            APP, api.AgentBuildContext(scope=api.AgentScope.SUBAGENT)
        )
        request = ModelRequest(
            model=FakeListChatModel(responses=["unused"]), messages=[HumanMessage("work")], runtime=Runtime(context={})
        )
        logical = next(h.middleware for h in hooks if h.placement == api.Placement.MODEL_LOGICAL)
        response = ModelResponse(result=[AIMessage("ok")])
        assert logical.wrap_model_call(request, lambda _: response) is response
        assert collector.bundle_for("0").host_outcome == "completed"
        assert not collector._end_embedded_turn(complete=True)

    asyncio.run(run())
