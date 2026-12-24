# Copyright (c) 2026 LingYi-Liang
# SPDX-License-Identifier: MIT

"""Replay whitelisted producer functions against the current public adapter and controlled tool results."""

import ast
import asyncio
import hashlib
import inspect
import logging
import runpy
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import deerflow_extension_api as api
import kleene as k
from deerflow.tools.builtins.task_tool import _task_result_command
from deerflow.utils.messages import message_content_to_text
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

srcs = {
    "6083-old-executor.py": "29f52cd018700b8fa7ee074ad74ca87263ade106",
    "6083-fixed-executor.py": "edf8459ec783298966a4d0ec4d80e1304027e7f2",
}


def extract(version):
    p = up / f"6083-{version}-executor.py"
    raw = p.read_bytes()
    if hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest() != srcs[p.name]:
        raise ValueError("Unexpected executor revision")
    tree = ast.parse(raw)
    tree.body = [
        o
        for o in tree.body
        if isinstance(o, ast.FunctionDef) and o.name in ("_terminal_direct_results", "_extract_final_result")
    ]
    env = {
        "logger": logging.getLogger("6083"),
        "Any": Any,
        "ToolMessage": ToolMessage,
        "AIMessage": AIMessage,
        "message_content_to_text": message_content_to_text,
    }
    exec(compile(tree, str(p), "exec"), env)
    return env["_extract_final_result"]


@tool(return_direct=True)
def summarize(item: str) -> str:
    """Produce the final artifact."""
    return "artifact-" + item


async def main(version):
    APP = m["APP"]
    s = m["_Stack"]()
    ctx = await s.start("case")
    info = m["TaskInfo"]("child-1", "case", "thread", "subagent", parent_task_id="case", agent_name="writer")
    store = m["ExtensionData"]("task-1")
    store.set(info)
    await s.collector.on_task_start(APP, store, info)
    local = {m["EXTENSION_TASK_STORE_KEY"]: store}
    hooks = s.contributor.contribute_middlewares(
        APP, m["AgentBuildContext"](scope=m["AgentScope"].SUBAGENT, agent_name="writer")
    )
    stages = {h.placement: h.middleware for h in hooks}
    P = m["Placement"]
    child = object.__new__(m["_Stack"])
    child.logical = stages[P.MODEL_LOGICAL]
    child.physical = stages[P.MODEL_PHYSICAL]
    history = [HumanMessage(content="Summarize.")]
    await child.model(local, history)
    calls = [dict(name="summarize", id="item-" + item, args={"item": item}, type="tool_call") for item in ["A", "B"]]
    history.append(AIMessage(content="preparing", tool_calls=calls))
    for call in reversed(calls):
        runtime = m["ToolRuntime"](
            state={}, context=local, config={}, stream_writer=lambda _: None, tool_call_id=call["id"], store=None
        )
        request = m["ToolCallRequest"](tool_call=call, tool=summarize, state={}, runtime=runtime)

        def invoke(req):
            return req.tool.invoke(req.tool_call)

        resp = stages[P.TOOL_VISIBLE].wrap_tool_call(
            request, lambda req: stages[P.TOOL_RAW].wrap_tool_call(req, invoke)
        )
        history.append(resp)
    state = {"messages": history}
    await stages[P.STANDARD].aafter_agent(state, m["Runtime"](context=local))
    await s.collector.on_task_stop(
        APP,
        store,
        replace(info, stop=api.TaskStopDetail("completed")) if hasattr(info, "stop") else info,
        m["TaskOutcome"].COMPLETED,
    )
    func = extract(version)
    extra = (
        {"return_direct_tools": {"summarize"}} if "return_direct_tools" in inspect.signature(func).parameters else {}
    )
    result = func(state, trace_id="recording", name="writer", **extra)
    cmd = _task_result_command(tool_call_id="task-1", status="completed", result=result)
    submit = dict(id="task-1", name="task", args={"name": "writer"}, type="tool_call")
    await s.tool(ctx, submit, result=cmd)
    await s.model(ctx, [AIMessage(content="", tool_calls=[submit]), cmd.update["messages"][0]])
    await s.stop(ctx)
    b = s.collector.bundle_for("case")
    path = out / f"df-6083-{version}.jsonl"
    k.write_jsonl(b, path)
    assert k.read_jsonl(path) == b
    d = k.diagnose(b, lang="en")
    print(version, repr(result), d["verdict"], d["failures"], [x["code"] for x in d["coverage"]])
    return d["verdict"]


if __name__ == "__main__":
    up, out = map(Path, sys.argv[1:])
    m = runpy.run_path(str(Path(__file__).with_name("test_async_observers.py")))
    rows = [asyncio.run(main(v)) for v in ("old", "fixed")]
    assert rows == ["FAIL", "PASS"]
