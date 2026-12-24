# Copyright (c) 2026 LingYi-Liang
# SPDX-License-Identifier: MIT

"""Read-only Kleene observers scoped to individual DeerFlow executions."""

from __future__ import annotations

import asyncio
import hashlib
import html
import itertools
import json
import logging
from collections import Counter, OrderedDict
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from pathlib import Path
from threading import RLock
from typing import Any, override
from uuid import uuid4
from weakref import ReferenceType, WeakValueDictionary, ref

from deerflow_extension_api import (
    AgentBuildContext,
    AgentScope,
    CompactionEvent,
    ContentKind,
    ExtensionData,
    MiddlewarePlacement,
    Placement,
    SystemModelRequest,
    SystemModelResult,
    SystemOperationKind,
    TaskInfo,
    TaskLifecycleContributor,
    TaskOutcome,
    canonical_hash,
    read_provenance,
    task_store_from_runtime,
)
from kleene import (
    ChildTask,
    Compaction,
    CoverageGap,
    DirectDelivery,
    EvidenceBundle,
    JsonlTraceSink,
    KleeneVerifier,
    LiveAlerts,
    ModelPhysicalRecord,
    ObservedMessage,
    RuntimeChecks,
    StateWindow,
    TaskReturn,
    ToolRawRecord,
    ToolVisibleRecord,
    TransformDecl,
    VerificationReport,
    canonical_json_sha256,
    content_sha256,
    diagnose,
    format_diagnosis,
    resolve_language,
)
from kleene.adapters.langgraph import observation_messages, observe_tool_calls, tool_result
from kleene.schema import MAX_TASK_DEPTH
from kleene.sdk import plain_text_digest
from langchain.agents import AgentState
from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ModelCallResult, ModelRequest, ModelResponse, ToolCallRequest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.config import get_config
from langgraph.runtime import Runtime
from langgraph.types import Command

# Read defensively as a plain dict key so the extension never imports harness internals.
logger = logging.getLogger(__name__)
_UNSCOPED_COMPACTION = not hasattr(CompactionEvent, "task_id")
_DEERFLOW_TOOL_TRANSFORMS_KEY = "deerflow_tool_transforms"
_DANGLING_PLACEHOLDER_PREFIXES = (
    "[Tool call was interrupted",
    "[Tool call could not be executed",
    "[write_file failed before execution",
)


def _is_placeholder(msg: ToolMessage, allow_legacy: bool) -> bool:
    provenance = read_provenance(msg)
    if provenance is not None:
        return provenance.content_kind == ContentKind.MIDDLEWARE_INJECTION
    return (
        allow_legacy
        and msg.status == "error"
        and isinstance(msg.content, str)
        and msg.content.startswith(_DANGLING_PLACEHOLDER_PREFIXES)
    )


def _extract_transforms(msg: Any) -> tuple[tuple[TransformDecl, ...], str | None]:
    kwargs = getattr(msg, "additional_kwargs", None)
    if not isinstance(kwargs, dict):
        return (), None
    raw_trail = kwargs.get(_DEERFLOW_TOOL_TRANSFORMS_KEY)
    if not isinstance(raw_trail, list):
        return (), None
    decls: list[TransformDecl] = []
    first_source: str | None = None
    for entry in raw_trail:
        if not isinstance(entry, dict) or not isinstance(entry.get("kind"), str):
            continue
        src = entry.get("source_sha256")
        if first_source is None and isinstance(src, str) and len(src) == 64:
            first_source = src
        decls.append(
            TransformDecl(
                kind=entry["kind"],
                by=str(entry.get("by", "unknown")),
                version=str(entry.get("version", "1")),
                source_sha256=src if isinstance(src, str) else None,
                unbound=(
                    entry["kind"] in ("truncated", "externalized")
                    and entry.get("by") == "ToolOutputBudgetMiddleware"
                    and entry.get("version", "1") == "1"
                    and src is None
                ),
            )
        )
    return tuple(decls), first_source


def _extract_tool_call_meta(request: ToolCallRequest) -> tuple[str, str, str]:
    tc = getattr(request, "tool_call", None)
    if isinstance(tc, dict):
        tc_id = str(tc.get("id") or "")
        name = str(tc.get("name") or "")
        args = tc.get("args", {})
    else:
        tc_id, name, args = "", "", {}
    return tc_id, name, canonical_json_sha256(args if isinstance(args, dict) else {})


def _preview(content: Any) -> str | None:
    # Pinned host's context_window._synopsis_for. Check the entire rendered
    # value, including the source prefix and exact omitted length.
    if isinstance(content, str) and len(content) > 400:
        return f"{content[:400]}\n[... elided {len(content) - 400} characters]"
    return None


def _envelope_digest(msg: ToolMessage, transforms: tuple[TransformDecl, ...], content: str | None) -> str | None:
    """Predict a complete DeerFlow request-local envelope from the independently seen visible result."""
    if not isinstance(content, str):
        return None
    meta = (msg.additional_kwargs or {}).get("deerflow_tool_meta")
    if not isinstance(meta, dict):
        return None
    status, source = meta.get("status"), meta.get("source")
    if status not in ("success", "error", "partial_success") or source not in (
        "tool_return",
        "exception",
        "progress_middleware",
    ):
        return None
    body = {"deerflow_tool_meta": {"status": status, "source": source}, "content": content}
    kinds = list(dict.fromkeys(t.kind for t in transforms if t.kind in ("truncated", "externalized")))
    if kinds:
        body["content_transforms"] = kinds
    return content_sha256(json.dumps(body, ensure_ascii=False))


def _elided_args_digest(request: ToolCallRequest, result: ToolMessage) -> str | None:
    # Optional write_file history rewrite. Reproduce its public message
    # format without importing private DeerFlow code or retaining arguments.
    call = getattr(request, "tool_call", None)
    if not isinstance(call, dict) or call.get("name") != "write_file":
        return None
    args = call.get("args")
    meta = (result.additional_kwargs or {}).get("deerflow_tool_meta")
    if not isinstance(meta, dict) or meta.get("status") != "success":
        return None
    if not isinstance(args, dict) or not isinstance(args.get("content"), str) or not args.get("path"):
        return None
    text = (
        f"[content elided: {len(args['content'])} chars; this write_file call succeeded and the file was read "
        "or modified again afterwards, so the on-disk file is the current version; "
        "call read_file on its path to see it]"
    )
    return canonical_json_sha256({**args, "content": text})


def _validate_trace_path(path: Path) -> None:
    directory = path.parent if path.suffix.lower() == ".jsonl" else path
    for item in (directory, *directory.parents):
        if item.exists():
            if not item.is_dir():
                raise ValueError(f"trace_path component {item!s} exists and is not a directory")
            break


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _terminal_text(content: Any) -> str | None:
    """Match DeerFlow's text projection without silently discarding non-text blocks."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return None
    parts = []
    for block in content:
        # DeerFlow reads the text field independently of the provider's block type.
        if isinstance(block, dict):
            block = block.get("text")
        if not isinstance(block, str):
            return None
        if block:
            parts.append(block)
    return "\n".join(parts)


def _receipt(raw: ToolRawRecord, msg: ToolMessage) -> TaskReturn:
    """Decode only the documented, unmodified plain-text wrapper.

    The stamp alone is not another observation of the child's answer. Unknown
    renderers and accepted checklist suffixes need an independent projection.
    """
    data = msg.additional_kwargs or {}
    declared = data.get("subagent_result_sha256")
    status = data.get("subagent_status", "unknown")
    observed = None
    prefix = "Task Succeeded. Result: "
    if (
        status == "completed"
        and declared
        and isinstance(msg.content, str)
        and msg.content.startswith(prefix)
        and not data.get("subagent_stop_reason")
        and "subagent_acceptance_verdict" not in data
        and not msg.artifact
    ):
        observed = _text_hash(msg.content[len(prefix) :])
    usage = data.get("subagent_token_usage")
    usage = usage if isinstance(usage, Mapping) else {}
    return TaskReturn(
        raw.run_id,
        raw.caller,
        raw.exec_seq,
        raw.tool_call_id,
        status,
        observed,
        usage.get("input_tokens"),
        usage.get("output_tokens"),
        declared,
    )


@dataclass(eq=False)
class _Run:
    """One verification unit owned by a lead task or standalone scope."""

    run_id: str
    thread_id: str
    task_id: str
    caller: str
    trace_path: Path | None
    allow_legacy_dangling_marker: bool
    alerts: LiveAlerts | None = None
    require_sdk: bool = False
    parent: _Run | None = None
    child: ChildTask | None = None
    child_index: int = 0
    final_sha256: str | None = None
    hosted: bool = False
    detached: bool = False
    depth: int = 0
    _tasks: dict[str, ReferenceType[_Run] | None] = field(default_factory=dict, repr=False)
    before_summary: tuple[tuple[str, ...], str | None] | None = None
    summary_calls: list[tuple[str, tuple[str, ...] | None]] = field(default_factory=list)
    direct_seqs: set[int] = field(default_factory=set)
    checks: RuntimeChecks = field(init=False, repr=False)
    bundle: EvidenceBundle = field(default_factory=lambda: EvidenceBundle(framework="deerflow"))
    stopped: bool = False
    _sink: JsonlTraceSink | None = None
    _trace_failed: bool = False
    _last_report: str | None = None
    _resolved_language: str | None = None
    _lock: RLock = field(default_factory=RLock)
    _exec_counter: itertools.count[int] = field(default_factory=lambda: itertools.count(1))
    _logical_counter: itertools.count[int] = field(default_factory=lambda: itertools.count(1))
    _exec_seq: ContextVar[int | None] = field(default_factory=lambda: ContextVar("kleene_exec", default=None))
    _logical: ContextVar[tuple[int, itertools.count[int]] | None] = field(
        default_factory=lambda: ContextVar("kleene_logical", default=None)
    )

    def __post_init__(self):
        self.checks = RuntimeChecks(self.bundle, self._lock, self._emit, self.alerts, self.require_sdk)
        # One index per lead execution. A reused task ID stays ambiguous even
        # after one of its stores is collected. Never retain a store for lookup.
        self._tasks[self.task_id] = None if self.task_id in self._tasks else ref(self)

    @classmethod
    def unbound(cls) -> _Run:
        """Isolate unidentified observations from tracing and standalone retention."""
        return cls("unbound", "", "unbound", "unbound", None, False, detached=True)

    @property
    def root(self) -> _Run:
        owner = self
        while owner.parent is not None:
            owner = owner.parent
        return owner

    def _emit(self, write: Callable[[JsonlTraceSink], None]) -> None:
        # Graph assembly may follow task start. Emit metadata with the first
        # observation, never at install time or for an unused graph. Contain I/O
        # failures so read-only tracing never discards a tool or model result.
        if self.trace_path is None or self._trace_failed:
            return
        try:
            if self._sink is None:
                if self.child is not None:
                    return
                self._sink = JsonlTraceSink.reserve(self.trace_path, framework="deerflow")
                self._sink.write_meta(self.bundle.mounted_stages)
            write(self._sink)
        except (OSError, UnicodeError, TypeError, ValueError) as exc:
            self._trace_failed = True
            self._sink = None
            logger.warning("Kleene trace write failed for %s: %s", self.trace_path, exc)
            if not any(g.code == "TRACE_IO_ERROR" for g in self.bundle.coverage_gaps):
                self.bundle.coverage_gaps.append(
                    CoverageGap(
                        code="TRACE_IO_ERROR",
                        message="Trace file I/O failed; observation continued in memory only.",
                        details={"error": str(exc)},
                    )
                )

    def mount(self, stages: frozenset[str]) -> None:
        with self._lock:
            if not stages <= self.bundle.mounted_stages:
                self.bundle.mounted_stages.update(stages)
                if self._sink is not None:
                    self._emit(lambda sink: sink.write_meta(self.bundle.mounted_stages))

    def record_coverage_gap(self, code: str, message: str, *, details: dict[str, Any] | None = None) -> None:
        gap = CoverageGap(code=code, message=message, details=dict(details or {}))
        with self._lock:
            # Lifecycle and assembly can both observe the same delegation.
            if code == "SUBAGENT_UNSUPPORTED" and any(g.code == code for g in self.bundle.coverage_gaps):
                return
            self.bundle.coverage_gaps.append(gap)
            self._emit(lambda sink: sink.write_coverage_gap(gap))

    @contextmanager
    def execution(self) -> Iterator[int]:
        seq = next(self._exec_counter)
        token = self._exec_seq.set(seq)
        try:
            yield seq
        finally:
            self._exec_seq.reset(token)

    @contextmanager
    def logical_call(self) -> Iterator[None]:
        token = self._logical.set((next(self._logical_counter), itertools.count(1)))
        try:
            yield
        finally:
            self._logical.reset(token)

    def record_tool_raw(self, request: ToolCallRequest, result: ToolMessage | Command) -> None:
        tc_id, name, args_hash = _extract_tool_call_meta(request)
        msg = tool_result(result, tc_id)
        if msg is None:
            self.record_coverage_gap(
                "MISSING_TOOL_TERMINATOR",
                "No matching tool result was observed.",
                details={"tool_call_id": tc_id, "tool_name": name},
            )
            return
        rec = ToolRawRecord(
            run_id=self.run_id,
            caller=self.caller,
            exec_seq=self._exec_seq.get() or next(self._exec_counter),
            tool_call_id=tc_id,
            tool_name=name,
            args_sha256=args_hash,
            raw_sha256=content_sha256(msg.content),
            status=str(getattr(msg, "status", None) or "success"),
            delegated=name == "task",
        )
        with self._lock:
            self.bundle.tool_raw.append(rec)
            if getattr(getattr(request, "tool", None), "return_direct", False) is True:
                self.direct_seqs.add(rec.exec_seq)
            self._emit(lambda sink: sink.write_tool_raw(rec))
            if name == "task":
                try:
                    receipt = _receipt(rec, msg)
                except (TypeError, ValueError, AttributeError):
                    receipt = TaskReturn(rec.run_id, rec.caller, rec.exec_seq, tc_id, "unknown")
                self.bundle.returns.append(receipt)
                self._emit(lambda sink: sink.write_task_return(receipt))
        self.checks.tool(rec)
        if name == "task":
            self.checks.boundaries()

    def start_child(self, info: TaskInfo, call_id: str) -> _Run:
        """Give the child independent counters and a shared lock for append-only trace writes."""
        with self._lock:
            child = ChildTask(
                info.task_id,
                call_id,
                self.run_id,
                self.caller,
                info.agent_name or None,
                self._exec_seq.get(),
                EvidenceBundle(framework="deerflow"),
            )
            self.bundle.children.append(child)
            index = len(self.bundle.children)
            self._emit(lambda sink: sink.write_child_start(child))
            branch = _Run(
                self.run_id,
                self.thread_id,
                info.task_id,
                info.task_id,
                self.trace_path,
                self.allow_legacy_dangling_marker,
                self.alerts,
                self.require_sdk,
                parent=self,
                child=child,
                child_index=index,
                hosted=True,
                depth=self.depth + 1,
                _tasks=self._tasks,
                bundle=child.evidence,
                _lock=self._lock,
            )
            if self._sink is not None:
                branch._sink = self._sink.child(index)
                branch._emit(lambda sink: sink.write_meta(branch.bundle.mounted_stages))
            return branch

    def direct_output(self, messages: list) -> str | None:
        """Accept only complete terminal batches of explicitly direct tools, in call order."""
        if not self.direct_seqs or not self.bundle.model_physical:
            return None
        start = next((i for i in range(len(messages) - 1, -1, -1) if isinstance(messages[i], AIMessage)), None)
        if start is None or not messages[start].tool_calls or messages[start].invalid_tool_calls:
            return None
        calls = observe_tool_calls(messages[start])
        tail = messages[start + 1 :]
        results = {msg.tool_call_id: msg for msg in tail if isinstance(msg, ToolMessage)}
        if (
            not calls
            or len({c.tool_call_id for c in calls}) != len(calls)
            or not len(results) == len(tail) == len(calls)
        ):
            return None
        before = self.bundle.model_physical[-1].visible_count
        if before is None:
            return None
        finished = {v.exec_seq for v in self.bundle.tool_visible[before:]}
        direct = []
        texts = []
        for call in calls:
            cid = call.tool_call_id
            msg = results.get(cid)
            matches = [r for r in self.bundle.tool_raw if r.tool_call_id == cid and r.exec_seq in finished]
            if not cid or len(matches) != 1 or msg is None:
                return None
            raw = matches[0]
            if (
                raw.exec_seq not in self.direct_seqs
                or raw.tool_name != call.tool_name
                or raw.args_sha256 != call.args_sha256
                or (msg.name and msg.name != raw.tool_name)
            ):
                return None
            direct.append(DirectDelivery(self.run_id, self.caller, raw.exec_seq, cid, content_sha256(msg.content)))
            texts.append(_terminal_text(msg.content))
        # A complete batch still proves a changed tool payload even if one
        # result cannot be projected to the text delivered to the parent.
        for item in direct:
            self.bundle.direct.append(item)
            self._emit(lambda sink: sink.write_direct(item))
        if None in texts:
            return None
        return "\n\n".join(text for text in texts if text) or None

    def stop_child(self, info: TaskInfo, outcome: TaskOutcome) -> None:
        with self._lock:
            if self.child is None or self.parent is None or self.stopped:
                return
            detail = getattr(info, "stop", None)
            status = detail.status if detail is not None else outcome.value
            if status not in ("completed", "failed", "cancelled", "aborted", "timed_out"):
                status = outcome.value
            self.record_outcome(outcome)
            self.child.finish(status, self.final_sha256 if status == "completed" else None)
            self.parent._emit(lambda sink: sink.write_child_stop(self.child_index, self.child))
            self.stopped = True

    def record_tool_visible(self, seq: int, request: ToolCallRequest, result: ToolMessage | Command) -> None:
        tc_id, name, _ = _extract_tool_call_meta(request)
        msg = tool_result(result, tc_id)
        if msg is None:
            return
        transforms, src_sha = _extract_transforms(msg)
        preview = _preview(msg.content)
        rec = ToolVisibleRecord(
            run_id=self.run_id,
            caller=self.caller,
            exec_seq=seq,
            tool_call_id=str(msg.tool_call_id or tc_id),
            tool_name=str(msg.name or name),
            visible_sha256=content_sha256(msg.content),
            preview_sha256=content_sha256(preview) if preview is not None else None,
            envelope_sha256=_envelope_digest(msg, transforms, msg.content),
            envelope_preview_sha256=_envelope_digest(msg, transforms, preview),
            elided_args_sha256=_elided_args_digest(request, msg),
            source_sha256=src_sha,
            transforms=transforms,
            status=str(getattr(msg, "status", None) or "success"),
        )
        with self._lock:
            self.bundle.tool_visible.append(rec)
            self._emit(lambda sink: sink.write_tool_visible(rec))

    def record_model_physical(self, request: ModelRequest) -> int | None:
        normalized = observation_messages(getattr(request, "messages", None))
        if normalized is None:
            self.record_coverage_gap("PARTIAL_HISTORY", "Cannot normalize the supplied model input.")
            return None
        logical = self._logical.get()
        logical_call, attempt = (logical[0], next(logical[1])) if logical else (next(self._logical_counter), 1)
        observed: list[ObservedMessage] = []
        for idx, msg in enumerate(normalized):
            role = str(getattr(msg, "type", "unknown"))
            if isinstance(msg, AIMessage):
                calls = observe_tool_calls(msg)
                observed.append(
                    ObservedMessage(
                        index=idx,
                        role="ai",
                        content_sha256=content_sha256(msg.content),
                        tool_calls=calls,
                    )
                )
            elif isinstance(msg, ToolMessage):
                transforms, src_sha = _extract_transforms(msg)
                observed.append(
                    ObservedMessage(
                        index=idx,
                        role="tool",
                        content_sha256=content_sha256(msg.content),
                        text_sha256=plain_text_digest(msg.content),
                        status=msg.status,
                        tool_call_id=str(msg.tool_call_id or ""),
                        tool_name=str(msg.name or ""),
                        source_sha256=src_sha,
                        transforms=transforms,
                        is_interrupted_placeholder=_is_placeholder(msg, self.allow_legacy_dangling_marker),
                    )
                )
            else:
                observed.append(
                    ObservedMessage(
                        index=idx,
                        role=role,
                        content_sha256=content_sha256(getattr(msg, "content", "")),
                    )
                )
        with self._lock:
            rec = ModelPhysicalRecord(
                run_id=self.run_id,
                caller=self.caller,
                logical_call=logical_call,
                attempt=attempt,
                messages=tuple(observed),
                visible_count=len(self.bundle.tool_visible),
            )
            self.bundle.model_physical.append(rec)
            self._emit(lambda sink: sink.write_model_physical(rec))
            index = len(self.bundle.model_physical)
            self._observe_state(getattr(request, "state", None), index)
        self.checks.request(index)
        return index

    def _observe_state(self, state: Any, index: int) -> None:
        snapshot = self.before_summary
        self.before_summary = None
        if not isinstance(state, Mapping):
            self._unobserved_summary()
            return
        stored = state.get("summary_text")
        if snapshot is None:
            # Older hosts send only detached compaction callbacks. A summary
            # present without an independent state window cannot be verified.
            self._unobserved_summary()
            if (
                _UNSCOPED_COMPACTION
                and self.hosted
                and stored
                and not self.bundle.windows
                and not any(g.code == "COMPACTION_UNSUPPORTED" for g in self.bundle.coverage_gaps)
            ):
                self.record_coverage_gap("COMPACTION_UNSUPPORTED", "No task-bound state window for this summary.")
            return
        before, old = snapshot
        if not isinstance(stored, str) or "messages" not in state:
            self._unobserved_summary()
            return
        try:
            new = canonical_hash(stored)
            if new == old and len(state["messages"]) >= len(before):
                self._unobserved_summary()
                return
            window = StateWindow(before, tuple(canonical_hash(m.content) for m in state["messages"]), new, index)
            self.bundle.windows.append(window)
            self._emit(lambda sink: sink.write_window(window))
            if _UNSCOPED_COMPACTION:
                self._match_local_summary(window)
        except (ValueError, TypeError, AttributeError, OverflowError, RecursionError):
            self.record_coverage_gap("COMPACTION_PARTIAL", "Unrecognized retained state.")

    def _unobserved_summary(self) -> None:
        if _UNSCOPED_COMPACTION and self.summary_calls:
            self.summary_calls.clear()
            self.record_coverage_gap("COMPACTION_PARTIAL", "A summary call has no matching persisted state change.")

    def _match_local_summary(self, window: StateWindow) -> None:
        """Use only task-local witnesses when the producer's event is anonymous.

        One observed model call must independently explain the complete state
        transition. An unmatched window remains UNKNOWN. Never use another
        task's callback, even when the hashes or completion times coincide.
        """
        attempts, self.summary_calls = self.summary_calls, []
        if len(attempts) != 1:
            return
        output, inputs = attempts[0]
        if output != window.stored or not inputs:
            return
        if Counter(window.before) != Counter(inputs) + Counter(window.kept):
            return
        declaration = Compaction(None, inputs, None, output, None, len(inputs), len(window.kept), summary_inputs=inputs)
        self.bundle.compactions.append(declaration)
        self._emit(lambda sink: sink.write_compaction(declaration))

    def record_outcome(self, outcome: TaskOutcome) -> None:
        """Keep task completion independent of verification. Never create a trace for an unused run."""
        with self._lock:
            self._unobserved_summary()
            self.bundle.host_outcome = outcome.value
            if self._sink is not None:
                self._emit(lambda sink: sink.write_meta(self.bundle.mounted_stages, host_outcome=outcome.value))

    def write_report(self, language: str) -> None:
        # Serialize late callbacks with the task-stop snapshot. Only refresh a
        # file we created and only while it still contains our previous output.
        with self._lock:
            if not (self.bundle.model_physical or self.bundle.tool_raw or self.bundle.coverage_gaps):
                return
            # A late event refreshes the original report in its original language.
            if self._resolved_language is None:
                self._resolved_language = resolve_language(language)
            summary = diagnose(self.bundle, lang=self._resolved_language)
            text = format_diagnosis(summary) + "\n"
            if self._sink is None:
                log = logger.info if summary["verdict"] == "PASS" else logger.warning
                log("Kleene · %s", text.rstrip())
                return
            path = self._sink.path.with_suffix(".report.txt")
            if self._last_report is None:
                with path.open("x", encoding="utf-8") as stream:
                    stream.write(text)
            else:
                with path.open("r+", encoding="utf-8") as stream:
                    if stream.read(len(self._last_report) + 1) != self._last_report:
                        logger.warning("Kleene report was edited. Leaving it untouched.")
                        return
                    stream.seek(0)
                    stream.write(text)
                    stream.truncate()
            self._last_report = text

    def verify(self) -> VerificationReport:
        with self._lock:
            return KleeneVerifier().verify(self.bundle)


def _request_identity(request: ToolCallRequest | ModelRequest) -> tuple[str, str, str]:
    """Recover standalone IDs without using LangGraph's per-node task ID."""
    runtime = getattr(request, "runtime", None)
    context = getattr(runtime, "context", None)
    config = getattr(runtime, "config", None) or getattr(request, "config", None)
    if not isinstance(config, Mapping):
        try:
            config = get_config()
        except RuntimeError:  # Direct middleware invocation outside a graph.
            config = {}
    execution = getattr(runtime, "execution_info", None)
    sources = (context, config.get("context"), config.get("configurable"), config)

    def get_id(key: str) -> str:
        for source in sources:
            if isinstance(source, Mapping) and source.get(key):
                return str(source[key])
        if key != "task_id" and getattr(execution, key, None):
            return str(getattr(execution, key))
        return ""

    return get_id("run_id"), get_id("thread_id"), get_id("task_id")


class DeerFlowKleeneCollector(TaskLifecycleContributor):
    """Route observations to host-owned task stores or bounded standalone runs."""

    MAX_RECENT_RUNS = 16

    def __init__(
        self,
        run_id: str | None = None,
        caller: str = "lead",
        trace_path: str | Path | None = None,
        allow_legacy_dangling_marker: bool = False,
        report_language: str | None = None,
        alerts: LiveAlerts | None = None,
        require_sdk: bool = False,
        observe_subagents: bool = True,
        observe_compaction: bool = False,
        require_summary_inputs: bool = False,
    ) -> None:
        self.run_id = run_id
        self._default_id = run_id or uuid4().hex
        self.caller = caller
        self.trace_path = Path(trace_path) if trace_path else None
        if self.trace_path is not None:
            _validate_trace_path(self.trace_path)
        self.allow_legacy_dangling_marker = allow_legacy_dangling_marker
        if report_language not in (None, "auto", "en", "zh"):
            raise ValueError("report_language must be 'auto', 'en' or 'zh'")
        self.report_language = report_language
        self.alerts = alerts
        self.require_sdk = require_sdk
        self.observe_subagents = observe_subagents
        self.observe_compaction = observe_compaction or require_summary_inputs
        self.require_summary_inputs = require_summary_inputs
        self._stages: frozenset[str] = frozenset()
        self._lock = RLock()
        # Only the host store (or an explicit standalone scope) owns a live
        # run. A skipped stop notification cannot leak an entire conversation.
        self._live: WeakValueDictionary[tuple[str, str], _Run] = WeakValueDictionary()
        self._inflight: dict[_Run, int] = {}
        self._recent: OrderedDict[tuple[str, str], _Run] = OrderedDict()
        self._current: ContextVar[ReferenceType[_Run] | None] = ContextVar("kleene_run", default=None)

    def mark_mounted_stages(self, stages: set[str]) -> None:
        """Declare observers constructed directly, outside a contributed stack."""
        with self._lock:
            self._stages = self._stages.union(stages)

    def is_synthetic_dangling_placeholder(self, msg: ToolMessage) -> bool:
        return _is_placeholder(msg, self.allow_legacy_dangling_marker)

    def _new(self, run_id: str, thread_id: str, task_id: str = "") -> _Run:
        return _Run(
            run_id,
            thread_id,
            task_id or run_id,
            self.caller,
            self.trace_path,
            self.allow_legacy_dangling_marker,
            alerts=self.alerts,
            require_sdk=self.require_sdk,
        )

    def _remember(self, run: _Run) -> None:
        key = (run.thread_id, run.run_id)
        self._recent[key] = run
        self._recent.move_to_end(key)
        if len(self._recent) > self.MAX_RECENT_RUNS:
            self._recent.popitem(last=False)

    def _lookup(self, run_id: str, thread_id: str = "", *, task_id: str = "") -> _Run | None:
        if run_id and thread_id:
            key = (thread_id, run_id)
            if live := self._live.get(key):
                return live
            for run in self._inflight:
                if (run.thread_id, run.run_id) == key:
                    return run
            return self._recent.get(key)
        # Never attribute partial IDs to whichever execution ran last.
        unique_all = list(dict.fromkeys([*self._live.values(), *self._inflight, *self._recent.values()]))
        if run_id:
            matches = [run for run in unique_all if run.run_id == run_id]
        elif task_id:
            matches = [
                run for run in unique_all if run.task_id == task_id and (not thread_id or run.thread_id == thread_id)
            ]
        elif thread_id:
            unique_active = list(dict.fromkeys([*self._live.values(), *self._inflight]))
            matches = [run for run in unique_active if run.thread_id == thread_id]
        else:
            return None
        return matches[0] if len(matches) == 1 else None

    def _resolve(self, run_id: str, thread_id: str = "", *, task_id: str = "") -> _Run:
        with self._lock:
            run = self._lookup(run_id, thread_id, task_id=task_id)
            if run is None and not run_id:
                run_id = task_id or thread_id or self._default_id
                run = self._lookup(run_id, thread_id)
            if run is None:
                run = self._new(run_id, thread_id, task_id)
            if (run.thread_id, run.run_id) not in self._live:
                self._remember(run)
            return run

    def _from_info(self, info: TaskInfo, scope_id: str) -> _Run:
        if info.kind == "lead":
            run = self._start(info.run_id or info.task_id, info.thread_id, info.task_id)
            run.hosted = True
            return run
        with self._lock:
            if not self.observe_subagents:
                parent = self._lookup("", info.thread_id, task_id=info.parent_task_id) if info.parent_task_id else None
                return parent or _Run.unbound()
            # The external call ID may repeat across sibling workers. Only the
            # host's parent task ID within this particular run establishes ownership.
            root = self._lookup(info.run_id, info.thread_id) if info.run_id else None
            if root is None or root.stopped:
                return _Run.unbound()
            entry = root._tasks.get(info.parent_task_id) if info.parent_task_id else None
            parent = entry() if entry else None
            if parent is None or parent.stopped or parent.task_id == info.task_id or parent.depth >= MAX_TASK_DEPTH:
                self._mark_subagent(root, info.agent_name)
                return _Run.unbound()
            # A batch item without a distinct dispatch ID has no provable receipt.
            return parent.start_child(info, scope_id if scope_id != info.task_id else "")

    def _stored_run(self, store: ExtensionData) -> _Run | None:
        if run := store.get(_Run):
            return run
        # The host seeds TaskInfo even if the start notification times out.
        # A new store is a new execution even when a continuation reuses IDs.
        if info := store.get(TaskInfo):
            return store.get_or_init(_Run, lambda: self._from_info(info, store.scope_id))
        return None

    def _start(self, run_id: str, thread_id: str, task_id: str) -> _Run:
        with self._lock:
            key = (thread_id, run_id)
            self._recent.pop(key, None)
            run = self._new(run_id, thread_id, task_id)
            self._live[key] = run
            return run

    def _stop(self, run: _Run) -> None:
        with self._lock:
            run.stopped = True
            key = (run.thread_id, run.run_id)
            if self._live.get(key) is run:
                del self._live[key]
                self._remember(run)

    @override
    async def on_task_start(self, app_store: ExtensionData, task_store: ExtensionData, info: TaskInfo) -> None:
        run = task_store.get_or_init(_Run, lambda: self._from_info(info, task_store.scope_id))
        if info.kind == "subagent" and not self.observe_subagents and not run.detached:
            self._mark_subagent(run, info.agent_name)
            if run.stopped:
                await self.report(run)
        self._current.set(ref(run))

    async def report(self, run: _Run) -> None:
        if self.report_language is None:
            return
        try:
            await asyncio.to_thread(run.write_report, self.report_language)
        except Exception as exc:
            # An optional report must never change the outcome of the task.
            logger.warning("Kleene report unavailable (%s). Check the trace separately.", type(exc).__name__)

    @override
    async def on_task_stop(
        self, app_store: ExtensionData, task_store: ExtensionData, info: TaskInfo, outcome: TaskOutcome
    ) -> None:
        # Stop may run in another asyncio task. Keep the store binding for
        # fire-and-forget compaction callbacks, even across a same-ID restart.
        run = task_store.get(_Run)
        if run is not None and info.kind == "subagent" and run.parent is not None:
            run.stop_child(info, outcome)
            run.parent.checks.boundaries()
            if self._bound() is run:
                self._current.set(None)
            owner = run.root
            if owner.stopped:
                await self.report(owner)
        if run is not None and info.kind == "lead":
            run.record_outcome(outcome)
            if self._bound() is run:
                self._current.set(None)
            self._stop(run)
            await self.report(run)

    @contextmanager
    def bind(self, run: _Run) -> Iterator[_Run]:
        """Keep a parent identity available to nested calls and subagent builds."""
        if run.child is not None or run.detached:
            token = self._current.set(ref(run))
            try:
                yield run
            finally:
                self._current.reset(token)
            return
        with self._lock:
            self._inflight[run] = self._inflight.get(run, 0) + 1
        token = self._current.set(ref(run))
        try:
            yield run
        finally:
            self._current.reset(token)
            with self._lock:
                remaining = self._inflight.get(run, 0) - 1
                if remaining > 0:
                    self._inflight[run] = remaining
                else:
                    self._inflight.pop(run, None)
                    if (run.thread_id, run.run_id) not in self._live and not run.stopped:
                        self._remember(run)

    @contextmanager
    def run_scope(self, run_id: str, *, thread_id: str = "") -> Iterator[EvidenceBundle]:
        """Bind identity-free standalone requests, including child asyncio tasks."""
        run = self._start(run_id, thread_id, run_id)
        try:
            with self.bind(run):
                yield run.bundle
        finally:
            self._stop(run)

    def _bound(self) -> _Run | None:
        binding = self._current.get()
        current = binding() if binding else None
        return current if current is not None and not current.stopped and not current.detached else None

    def for_request(self, request: ToolCallRequest | ModelRequest, stages: frozenset[str] | None) -> _Run:
        store = task_store_from_runtime(getattr(request, "runtime", None))
        run = self._stored_run(store) if store is not None else None
        if run is None:
            run_id, thread_id, task_id = _request_identity(request)
            if not (run_id or thread_id or task_id) and store is not None:
                task_id = store.scope_id
            else:
                bound = self._bound()
                if bound is not None and (
                    (not run_id or bound.run_id == run_id)
                    and (not thread_id or bound.thread_id == thread_id)
                    and (not task_id or bound.task_id == task_id)
                ):
                    run = bound
            if run is None:
                run = self._resolve(run_id, thread_id, task_id=task_id)
        run.mount(stages if stages is not None else self._stages)
        return run

    def for_compaction(self, store: ExtensionData, event: CompactionEvent) -> _Run | None:
        if run := self._stored_run(store):
            return run
        run_id, task_id, thread_id = (getattr(event, name, None) for name in ("run_id", "task_id", "thread_id"))
        if run_id or task_id or thread_id:
            return self._resolve(run_id or "", thread_id or "", task_id=task_id or "")
        # Manual /compact has no execution identity. Never charge it to
        # whichever task happens to be running on the notification loop.
        if store.scope_id == "detached":
            return None
        return self._resolve("", task_id=store.scope_id)

    @staticmethod
    def _mark_subagent(run: _Run, agent_name: str | None) -> None:
        run.record_coverage_gap(
            "SUBAGENT_UNSUPPORTED",
            "Subagent execution is outside lead-agent verification coverage.",
            details={"run_id": run.run_id, "agent_name": agent_name},
        )

    def observe_subagent_build(self, agent_name: str | None) -> None:
        # AgentBuildContext carries no task IDs. The lifecycle hook covers
        # cross-loop builds. Never infer a parent from the last global run.
        run = self._bound()
        if self.observe_subagents and run is not None and run.hosted:
            return
        if run is None and self.run_id:
            run = self._resolve(self.run_id)
        if run is not None:
            self._mark_subagent(run, agent_name)

    def _select(self, run_id: str | None, thread_id: str) -> _Run:
        if run_id is None:
            if bound := self._bound():
                return bound
            with self._lock:
                run = self._lookup(self._default_id, "")
                if run is None:
                    raise KeyError(("", self._default_id))
                return run
        with self._lock:
            run = self._lookup(run_id, thread_id)
            if run is None:
                raise KeyError((thread_id, run_id))
            return run

    @property
    def bundle(self) -> EvidenceBundle:
        return self._select(None, "").bundle

    def bundle_for(self, run_id: str, *, thread_id: str = "") -> EvidenceBundle:
        return self._select(run_id, thread_id).bundle

    def verify(self, run_id: str | None = None, *, thread_id: str = "") -> VerificationReport:
        return self._select(run_id, thread_id).verify()

    def _end_embedded_turn(self, *, complete: bool) -> list[EvidenceBundle]:
        """Drain a dedicated one-turn collector. Never synthesize a host outcome."""
        with self._lock:
            runs = list(dict.fromkeys((*self._recent.values(), *self._inflight)))
            self._recent.clear()
        observations = []
        for run in runs:
            if run.hosted or run.child is not None:
                continue
            with run._lock:
                run._unobserved_summary()
                if not complete:
                    run.record_coverage_gap("EMBEDDED_INCOMPLETE", "The embedded invocation did not finish.")
                observations.append(run.bundle)
        return observations


class _Observer(AgentMiddleware[AgentState]):
    placement: Placement
    child_scope = False

    def __init__(self, collector: DeerFlowKleeneCollector, stages: frozenset[str] | None = None) -> None:
        super().__init__()
        self._collector = collector
        self._stages = stages
        if stages is None:
            collector.mark_mounted_stages({self.placement.value})

    def _run(self, request: ToolCallRequest | ModelRequest) -> _Run:
        if self.child_scope:
            store = task_store_from_runtime(getattr(request, "runtime", None))
            info = store.get(TaskInfo) if store is not None else None
            # The 0.2.9 host passes identity to on_task_start only. Its
            # extension-owned binding is sufficient even without a seeded TaskInfo.
            local = store.get(_Run) if store is not None else None
            if local is not None and local.detached:
                return local
            if (info is None and (local is None or local.child is None)) or (
                info is not None and info.kind != "subagent"
            ):
                # An unidentified child call must not write into the lead's timeline.
                bound = self._collector._bound()
                if bound is not None:
                    self._collector._mark_subagent(bound, None)
                return _Run.unbound()
        return self._collector.for_request(request, self._stages)

    def _observe[T](self, run: _Run, record: Callable[..., T], *args: Any) -> T | None:
        # Never include the host handler in this guard. Its exceptions and
        # cancellation must propagate, and a successful tool must not be retried.
        try:
            return record(*args)
        except Exception:
            run.record_coverage_gap(
                "PARTIAL_HISTORY",
                "The observer could not record the supplied data.",
                details={"run_id": run.run_id, "caller": run.caller, "stage": self.placement.value},
            )
            return None


class ToolVisibleObserverMiddleware(_Observer):
    placement = Placement.TOOL_VISIBLE

    @override
    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        with self._collector.bind(self._run(request)) as run, run.execution() as seq:
            result = handler(request)
            self._observe(run, run.record_tool_visible, seq, request, result)
            return result

    @override
    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        with self._collector.bind(self._run(request)) as run, run.execution() as seq:
            result = await handler(request)
            self._observe(run, run.record_tool_visible, seq, request, result)
            return result


class ToolRawObserverMiddleware(_Observer):
    placement = Placement.TOOL_RAW

    @override
    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        run = self._run(request)
        result = handler(request)
        self._observe(run, run.record_tool_raw, request, result)
        return result

    @override
    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        run = self._run(request)
        result = await handler(request)
        self._observe(run, run.record_tool_raw, request, result)
        return result


class ModelLogicalObserverMiddleware(_Observer):
    placement = Placement.MODEL_LOGICAL

    @override
    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelCallResult:
        with self._collector.bind(self._run(request)) as run, run.logical_call():
            return handler(request)

    @override
    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelCallResult:
        with self._collector.bind(self._run(request)) as run, run.logical_call():
            return await handler(request)


class ModelPhysicalObserverMiddleware(_Observer):
    placement = Placement.MODEL_PHYSICAL

    @override
    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelCallResult:
        run = self._run(request)
        index = self._observe(run, run.record_model_physical, request)
        with run.checks.scope(index):
            response = handler(request)
        self._observe(run, run.checks.response, index, response)
        return response

    @override
    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelCallResult:
        run = self._run(request)
        index = self._observe(run, run.record_model_physical, request)
        with run.checks.scope(index):
            response = await handler(request)
        self._observe(run, run.checks.response, index, response)
        return response


class ChildOutputObserver(AgentMiddleware[AgentState]):
    """Observe the final state, not an intermediate assistant turn or the parent's own receipt."""

    def __init__(self, collector: DeerFlowKleeneCollector):
        super().__init__()
        self._collector = collector

    def after_agent(self, state: AgentState, runtime: Runtime) -> None:
        store = task_store_from_runtime(runtime)
        run = store.get(_Run) if store is not None else None
        if run is None or run.child is None:
            return
        messages = state.get("messages") or []
        final = messages[-1] if messages else None
        with run._lock:
            run.final_sha256 = None
            try:
                if (
                    isinstance(final, AIMessage)
                    and not final.tool_calls
                    and not final.invalid_tool_calls
                    and (text := _terminal_text(final.content))
                ):
                    run.final_sha256 = _text_hash(text)
                elif isinstance(final, ToolMessage) and (text := run.direct_output(messages)):
                    run.final_sha256 = _text_hash(text)
            except (UnicodeError, ValueError, TypeError, AttributeError):
                run.record_coverage_gap("CHILD_OUTPUT_UNOBSERVED", "Unsupported terminal message format.")

    async def aafter_agent(self, state: AgentState, runtime: Runtime) -> None:
        self.after_agent(state, runtime)


class BeforeCompactionObserver(AgentMiddleware[AgentState]):
    """Optional state observer. Never hash the escaped durable-context prompt as the summary."""

    def __init__(self, collector: DeerFlowKleeneCollector):
        super().__init__()
        self._collector = collector

    def before_model(self, state: AgentState, runtime: Runtime) -> None:
        store = task_store_from_runtime(runtime)
        run = self._collector._stored_run(store) if store is not None else None
        if run is None:
            return
        with run._lock:
            run.before_summary = None
            try:
                previous = state.get("summary_text")
                run.before_summary = (
                    tuple(canonical_hash(m.content) for m in state["messages"]),
                    canonical_hash(previous) if isinstance(previous, str) else None,
                )
            except (ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError):
                run.record_coverage_gap("COMPACTION_PARTIAL", "Unrecognized pre-compaction state.")

    async def abefore_model(self, state: AgentState, runtime: Runtime) -> None:
        self.before_model(state, runtime)


def _summary_input(request: SystemModelRequest) -> tuple[str, ...] | None:
    """Return digests for a complete, single-block text projection. Never persist the prompt."""
    if len(request.messages) != 1 or not isinstance(request.messages[0], str):
        return None
    prompt = request.messages[0]
    if prompt.count("<new_messages>\n") != 1 or prompt.count("\n</new_messages>") != 1:
        return None
    body = prompt.partition("<new_messages>\n")[2].partition("\n</new_messages>")[0]
    hashes = []
    for line in body.split("\n"):
        role, sep, content = line.partition(": ")
        if not sep or role not in ("AI", "Human", "System", "Tool"):
            return None
        hashes.append(canonical_hash(html.unescape(content)))
    return tuple(hashes) or None


class KleeneCompactionObserver:
    """Record public compaction declarations and independently captured state transitions."""

    def __init__(self, collector: DeerFlowKleeneCollector) -> None:
        self._collector = collector

    async def on_system_model_call(
        self,
        app_store: ExtensionData,
        task_store: ExtensionData,
        kind: SystemOperationKind,
        request: SystemModelRequest,
        result: SystemModelResult,
    ) -> None:
        if kind != SystemOperationKind.SUMMARIZATION or result.response is None or result.error is not None:
            return
        run = task_store.get(_Run)
        if run is None:
            return
        response = result.response
        try:
            text = getattr(response, "content", None)
            if not isinstance(text, str) or not text.strip():
                return
            reason = (getattr(response, "response_metadata", None) or {}).get("finish_reason")
            inputs = _summary_input(request) if reason in (None, "stop", "end_turn") else None
            with run._lock:
                run.summary_calls.append((canonical_hash(text.strip()), inputs))
                if len(run.summary_calls) > 32:
                    # A dropped observation makes the next association ambiguous.
                    run.summary_calls.pop(0)
                    run.record_coverage_gap("COMPACTION_PARTIAL", "Too many pending summary observations.")
        except (AttributeError, ValueError, TypeError):
            run.record_coverage_gap("COMPACTION_PARTIAL", "Unrecognized summary call.")

    async def on_context_compacted(
        self,
        app_store: ExtensionData,
        task_store: ExtensionData,
        event: CompactionEvent,
    ) -> None:
        run = self._collector.for_compaction(task_store, event)
        if run is None:
            return
        if (
            self._collector.observe_compaction
            and not _UNSCOPED_COMPACTION
            and event.transform_kind == "summarization"
            and event.transform_version == "2"
            and getattr(event, "run_id", None) == run.run_id
            and getattr(event, "task_id", None) == run.task_id
            and getattr(event, "thread_id", None) == run.thread_id
        ):
            try:
                c = Compaction(
                    None,
                    tuple(event.source_content_hashes),
                    None,
                    event.output_content_hash,
                    None,
                    event.compacted_message_count,
                    event.kept_message_count,
                )
                with run._lock:
                    attempts = run.summary_calls
                    run.summary_calls = []
                    if self._collector.require_summary_inputs:
                        run.mount(frozenset({"summary_inputs"}))
                    if len(attempts) == 1 and attempts[0] == (c.summary, c.sources):
                        c = replace(c, summary_inputs=attempts[0][1])
                    elif attempts:
                        run.record_coverage_gap(
                            "COMPACTION_PARTIAL", "Cannot uniquely match serialized summary inputs."
                        )
                    run.bundle.compactions.append(c)
                    run._emit(lambda sink: sink.write_compaction(c))
            except (ValueError, TypeError):
                run.record_coverage_gap("COMPACTION_PARTIAL", "Unrecognized compaction declaration.")
        else:
            run.record_coverage_gap(
                "COMPACTION_UNSUPPORTED",
                "No compatible compaction state boundary was observed.",
                details={
                    "transform_kind": event.transform_kind,
                    "compacted_message_count": event.compacted_message_count,
                    "kept_message_count": event.kept_message_count,
                    "run_id": run.run_id,
                },
            )
        if run.stopped:
            owner = run.root
            if owner.stopped:
                await self._collector.report(owner)


class KleeneMiddlewareContributor:
    """DeerFlow ``MiddlewareContributor`` mounting read-only Kleene observers."""

    def __init__(
        self,
        collector: DeerFlowKleeneCollector,
        *,
        mount_tool_raw: bool = True,
        mount_tool_visible: bool = True,
        mount_model_logical: bool = True,
        mount_model_physical: bool = True,
    ) -> None:
        self._collector = collector
        self._observers = (
            (mount_tool_visible, ToolVisibleObserverMiddleware),
            (mount_tool_raw, ToolRawObserverMiddleware),
            (mount_model_logical, ModelLogicalObserverMiddleware),
            (mount_model_physical, ModelPhysicalObserverMiddleware),
        )

    def contribute_middlewares(self, app_store: ExtensionData, ctx: AgentBuildContext) -> list[MiddlewarePlacement]:
        if ctx.scope == AgentScope.SUBAGENT:
            self._collector.observe_subagent_build(ctx.agent_name)
            if not self._collector.observe_subagents:
                return []

        observers = [observer for enabled, observer in self._observers if enabled]
        stages = frozenset(observer.placement.value for observer in observers)
        placements = []
        for observer in observers:
            middleware = observer(self._collector, stages)
            middleware.child_scope = ctx.scope == AgentScope.SUBAGENT
            placements.append(MiddlewarePlacement(middleware, observer.placement, scope=ctx.scope))
        if self._collector.observe_compaction:
            placements.append(
                MiddlewarePlacement(BeforeCompactionObserver(self._collector), Placement.STANDARD, scope=ctx.scope)
            )
        if ctx.scope == AgentScope.SUBAGENT:
            placements.append(
                MiddlewarePlacement(ChildOutputObserver(self._collector), Placement.STANDARD, scope=ctx.scope)
            )
        return placements
