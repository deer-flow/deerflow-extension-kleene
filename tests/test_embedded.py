# Copyright (c) 2026 LingYi-Liang
# SPDX-License-Identifier: MIT

"""Exercise the actual embedded DeerFlow graph and terminal parser with an offline model."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from kleene import KleeneVerifier, content_sha256, read_jsonl
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool


@tool
def build_state() -> str:
    """Read the build status."""
    with Path("calls.txt").open("a", encoding="utf-8") as log:
        log.write("SUCCESS\n")
    return "SUCCESS"


class LocalModel(BaseChatModel):
    model: str = "local"

    @property
    def _llm_type(self):
        return "local"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, **kwargs):
        results = [m.content for m in messages if isinstance(m, ToolMessage)]
        if results:
            answer = AIMessage(content=results[-1])
        else:
            answer = AIMessage(content="", tool_calls=[{"id": "read-1", "name": "build_state", "args": {}}])
        return ChatResult(generations=[ChatGeneration(message=answer)])


_CLIENT = """
from contextlib import closing
import sys
from kleene.deerflow import chat_once, stream_once

if sys.argv[1] == "chat":
    print(chat_once("Read build status"))
else:
    with closing(stream_once("Read build status")) as events:
        for event in events:
            if event.type == "messages-tuple" and event.data.get("type") == "tool" and sys.argv[1] == "close":
                print("closed after tool")
                break
            if event.type == "end":
                print("end")
"""


def _run(work: Path, mode: str):
    # Child processes keep the host's configuration cache and checkpointer out of the test runner.
    config = {
        "models": [{"name": "local", "model": "local", "use": "test_embedded:LocalModel", "supports_thinking": False}],
        "sandbox": {"use": "deerflow.sandbox.local:LocalSandboxProvider"},
        "tools": [{"name": "build_state", "group": "ci", "use": "test_embedded:build_state"}],
        "tool_groups": [{"name": "ci"}],
        "database": {"backend": "memory"},
        "memory": {"enabled": False},
        "title": {"enabled": False},
        "summarization": {"enabled": False},
        "plugins": [
            {
                "use": "deerflow_extension_kleene:install",
                "config": {"trace_path": str(work / "traces"), "report_language": "zh"},
            }
        ],
    }
    (work / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
    (work / "extensions_config.json").write_text("{}", encoding="utf-8")
    home = work / "home"
    home.mkdir()
    paths = [str(Path(__file__).resolve().parent)]
    paths.extend(str(Path(p).absolute()) for p in os.getenv("PYTHONPATH", "").split(os.pathsep) if p)
    keep = {"SYSTEMROOT", "WINDIR", "COMSPEC", "PATH", "PATHEXT", "SYSTEMDRIVE", "TMP", "TEMP", "TMPDIR"}
    env = {k: v for k, v in os.environ.items() if k.upper() in keep}
    env.update(
        HOME=str(home),
        USERPROFILE=str(home),
        PYTHONPATH=os.pathsep.join(paths),
        PYTHONUTF8="1",
        PYTHON_DOTENV_DISABLED="1",
        DEER_FLOW_PROJECT_ROOT=str(work),
        DEER_FLOW_HOME=str(home),
        DEER_FLOW_CONFIG_PATH=str(work / "config.yaml"),
        DEER_FLOW_EXTENSIONS_CONFIG_PATH=str(work / "extensions_config.json"),
    )
    args = ["-m", "kleene", "deerflow", mode, "Read build status"] if mode.startswith("--") else ["-c", _CLIENT, mode]
    result = subprocess.run(
        [sys.executable, "-B", *args], cwd=work, env=env, capture_output=True, encoding="utf-8", timeout=90
    )
    assert result.returncode == 0, result.stderr
    assert (work / "calls.txt").read_text(encoding="utf-8").splitlines() == ["SUCCESS"]
    return result.stdout


@pytest.mark.parametrize("mode", ["chat", "stream", "--print", "--json", "--cli"])
def test_embedded_handoff(tmp_path, mode):
    output = _run(tmp_path, mode)
    if mode == "--json":
        events = [json.loads(line) for line in output.splitlines()]
        assert events[-1]["type"] == "end"
        answer = [e["data"]["messages"][-1]["content"] for e in events if e["type"] == "values"][-1]
    else:
        answer = output.strip()
    if mode == "stream":
        assert answer == "end"
    elif answer != "SUCCESS":
        # The echo model sees the host's exact model-facing projection.
        assert json.loads(answer) == {
            "deerflow_tool_meta": {"status": "success", "source": "tool_return"},
            "content": "SUCCESS",
        }

    [trace] = (tmp_path / "traces").rglob("*.jsonl")
    bundle = read_jsonl(trace)
    assert {"tool_raw", "tool_visible", "model_logical", "model_physical"} <= bundle.mounted_stages
    [raw], [visible] = bundle.tool_raw, bundle.tool_visible
    assert raw.tool_call_id == visible.tool_call_id == "read-1"
    assert raw.raw_sha256 == visible.visible_sha256 == content_sha256("SUCCESS")
    assert len(bundle.model_physical) == 2
    if mode != "stream":
        [sent] = [m for m in bundle.model_physical[-1].messages if m.role == "tool"]
        assert sent.content_sha256 == content_sha256(answer)
    assert bundle.host_outcome is None
    assert KleeneVerifier().verify(bundle).verdict == "PASS"
    report = trace.with_suffix(".report.txt").read_text(encoding="utf-8")
    assert "PASS" in report and "宿主任务" in report


def test_embedded_stream_closed_after_tool(tmp_path):
    assert _run(tmp_path, "close").strip() == "closed after tool"
    traces = tmp_path / "traces"
    assert not list(traces.rglob("*.report.txt"))
    [trace] = traces.rglob("*.jsonl")
    bundle = read_jsonl(trace)
    assert bundle.coverage_gaps and KleeneVerifier().verify(bundle).verdict == "UNKNOWN"
