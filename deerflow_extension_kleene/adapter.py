# Copyright (c) 2026 LingYi-Liang
# SPDX-License-Identifier: MIT

"""Read-only Kleene observers scoped to individual DeerFlow lead executions."""

from __future__ import annotations

import itertools
import logging
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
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
    TaskInfo,
    TaskLifecycleContributor,
    TaskOutcome,
    read_provenance,
    task_store_from_runtime,
)
from kleene import (
    CoverageGap,
    EvidenceBundle,
    JsonlTraceSink,
    KleeneVerifier,
    ModelPhysicalRecord,
    ObservedMessage,
    ObservedToolCall,
    ToolRawRecord,
    ToolVisibleRecord,
    TransformDecl,
    VerificationReport,
    canonical_json_sha256,
    content_sha256,
)
from langchain.agents import AgentState
from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ModelCallResult, ModelRequest, ModelResponse, ToolCallRequest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.config import get_config
from langgraph.types import Command

# Read defensively as a plain dict key so the extension never imports harness internals.
logger = logging.getLogger(__name__)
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
            )
        )
    return tuple(decls), first_source


def _tool_result(result: ToolMessage | Command, call_id: str) -> ToolMessage | None:
    # Kleene pairs exactly one raw/visible record per exec_seq. A Command
    # can also carry history or messages produced by other calls.
    if isinstance(result, ToolMessage):
        return result
    if isinstance(result, Command):
        messages = result.update.get("messages") if isinstance(result.update, dict) else result.update
        if isinstance(messages, list):
            return next((m for m in messages if isinstance(m, ToolMessage) and m.tool_call_id == call_id), None)
    return None


def _extract_tool_call_meta(request: ToolCallRequest) -> tuple[str, str, str]:
    tc = getattr(request, "tool_call", None)
    if isinstance(tc, dict):
        tc_id = str(tc.get("id") or "")
        name = str(tc.get("name") or "")
        args = tc.get("args", {})
    else:
        tc_id, name, args = "", "", {}
    return tc_id, name, canonical_json_sha256(args if isinstance(args, dict) else {})


def _validate_trace_path(path: Path) -> None:
    if path.suffix.lower() == ".jsonl":
        if path.parent.exists() and not path.parent.is_dir():
            raise ValueError(f"trace_path parent {path.parent!s} exists and is not a directory")
    elif path.exists() and not path.is_dir():
        raise ValueError(f"trace_path {path!s} exists and is not a directory or .jsonl file")


def _reserve_trace(path: Path) -> JsonlTraceSink:
    # JsonlTraceSink always appends. Reserve the file exclusively, even
    # across processes/restarts, and never interpolate untrusted run IDs.
    if path.suffix.lower() == ".jsonl" and not path.is_dir():
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            path.touch(exist_ok=False)
        except FileExistsError:
            path = path.with_name(f"{path.stem}-{uuid4().hex}.jsonl")
            path.touch(exist_ok=False)
    else:
        path.mkdir(parents=True, exist_ok=True)
        path = path / f"{uuid4().hex}.jsonl"
        path.touch(exist_ok=False)
    return JsonlTraceSink(path, framework="deerflow")


@dataclass(eq=False)
class _Run:
    """One verification unit. Kleene 0.1 keys by sequence, not by run ID."""

    run_id: str
    thread_id: str
    task_id: str
    caller: str
    trace_path: Path | None
    allow_legacy_dangling_marker: bool
    bundle: EvidenceBundle = field(default_factory=lambda: EvidenceBundle(framework="deerflow"))
    stopped: bool = False
    _sink: JsonlTraceSink | None = None
    _trace_failed: bool = False
    _lock: RLock = field(default_factory=RLock)
    _exec_counter: itertools.count[int] = field(default_factory=lambda: itertools.count(1))
    _logical_counter: itertools.count[int] = field(default_factory=lambda: itertools.count(1))
    _exec_seq: ContextVar[int | None] = field(default_factory=lambda: ContextVar("kleene_exec", default=None))
    _logical: ContextVar[tuple[int, itertools.count[int]] | None] = field(
        default_factory=lambda: ContextVar("kleene_logical", default=None)
    )

    def _emit(self, write: Callable[[JsonlTraceSink], None]) -> None:
        # Graph assembly may follow task start. Emit metadata with the first
        # observation, never at install time or for an unused graph. Contain I/O
        # failures so read-only tracing never discards a tool or model result.
        if self.trace_path is None or self._trace_failed:
            return
        try:
            if self._sink is None:
                self._sink = _reserve_trace(self.trace_path)
                self._sink.write_meta(self.bundle.mounted_stages)
            write(self._sink)
        except OSError as exc:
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
        msg = _tool_result(result, tc_id)
        if msg is None:
            return
        rec = ToolRawRecord(
            run_id=self.run_id,
            caller=self.caller,
            exec_seq=self._exec_seq.get() or next(self._exec_counter),
            tool_call_id=str(msg.tool_call_id or tc_id),
            tool_name=str(msg.name or name),
            args_sha256=args_hash,
            raw_sha256=content_sha256(msg.content),
            status=str(getattr(msg, "status", None) or "success"),
        )
        with self._lock:
            self.bundle.tool_raw.append(rec)
            self._emit(lambda sink: sink.write_tool_raw(rec))

    def record_tool_visible(self, seq: int, request: ToolCallRequest, result: ToolMessage | Command) -> None:
        tc_id, name, _ = _extract_tool_call_meta(request)
        msg = _tool_result(result, tc_id)
        if msg is None:
            return
        transforms, src_sha = _extract_transforms(msg)
        rec = ToolVisibleRecord(
            run_id=self.run_id,
            caller=self.caller,
            exec_seq=seq,
            tool_call_id=str(msg.tool_call_id or tc_id),
            tool_name=str(msg.name or name),
            visible_sha256=content_sha256(msg.content),
            source_sha256=src_sha,
            transforms=transforms,
            status=str(getattr(msg, "status", None) or "success"),
        )
        with self._lock:
            self.bundle.tool_visible.append(rec)
            self._emit(lambda sink: sink.write_tool_visible(rec))

    def record_model_physical(self, request: ModelRequest) -> None:
        logical = self._logical.get()
        logical_call, attempt = (logical[0], next(logical[1])) if logical else (next(self._logical_counter), 1)
        observed: list[ObservedMessage] = []
        for idx, msg in enumerate(getattr(request, "messages", None) or ()):
            role = str(getattr(msg, "type", "unknown"))
            if isinstance(msg, AIMessage):
                calls = tuple(
                    ObservedToolCall(
                        position=pos,
                        tool_call_id=str(tc.get("id") or ""),
                        tool_name=str(tc.get("name") or ""),
                        args_sha256=canonical_json_sha256(
                            tc.get("args", {}) if isinstance(tc.get("args"), dict) else {}
                        ),
                    )
                    for pos, tc in enumerate(msg.tool_calls or ())
                    if isinstance(tc, dict)
                )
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
        rec = ModelPhysicalRecord(
            run_id=self.run_id,
            caller=self.caller,
            logical_call=logical_call,
            attempt=attempt,
            messages=tuple(observed),
        )
        with self._lock:
            self.bundle.model_physical.append(rec)
            self._emit(lambda sink: sink.write_model_physical(rec))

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
    ) -> None:
        self.run_id = run_id
        self._default_id = run_id or uuid4().hex
        self.caller = caller
        self.trace_path = Path(trace_path) if trace_path else None
        if self.trace_path is not None:
            _validate_trace_path(self.trace_path)
        self.allow_legacy_dangling_marker = allow_legacy_dangling_marker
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
            run_id, thread_id, task_id or run_id, self.caller, self.trace_path, self.allow_legacy_dangling_marker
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

    def _from_info(self, info: TaskInfo) -> _Run:
        if info.kind == "lead":
            return self._start(info.run_id or info.task_id, info.thread_id, info.task_id)
        if info.parent_task_id:
            with self._lock:
                if parent := self._lookup("", info.thread_id, task_id=info.parent_task_id):
                    return parent
        return self._resolve(info.run_id or info.parent_task_id or info.task_id, info.thread_id, task_id=info.task_id)

    def _stored_run(self, store: ExtensionData) -> _Run | None:
        if run := store.get(_Run):
            return run
        # The host seeds TaskInfo even if the start notification times out.
        # A new store is a new execution even when a continuation reuses IDs.
        if info := store.get(TaskInfo):
            return store.get_or_init(_Run, lambda: self._from_info(info))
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
        run = task_store.get_or_init(_Run, lambda: self._from_info(info))
        if info.kind == "subagent":
            self._mark_subagent(run, info.agent_name)
        self._current.set(ref(run))

    @override
    async def on_task_stop(
        self, app_store: ExtensionData, task_store: ExtensionData, info: TaskInfo, outcome: TaskOutcome
    ) -> None:
        # Stop may run in another asyncio task. Keep the store binding for
        # fire-and-forget compaction callbacks, even across a same-ID restart.
        run = task_store.get(_Run)
        if run is not None and info.kind == "lead":
            if self._bound() is run:
                self._current.set(None)
            self._stop(run)

    @contextmanager
    def bind(self, run: _Run) -> Iterator[_Run]:
        """Keep a parent identity available to nested calls and subagent builds."""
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
        return current if current is not None and not current.stopped else None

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
        if event.run_id or event.task_id or event.thread_id:
            return self._resolve(event.run_id or "", event.thread_id or "", task_id=event.task_id or "")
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


class _Observer(AgentMiddleware[AgentState]):
    placement: Placement

    def __init__(self, collector: DeerFlowKleeneCollector, stages: frozenset[str] | None = None) -> None:
        super().__init__()
        self._collector = collector
        self._stages = stages
        if stages is None:
            collector.mark_mounted_stages({self.placement.value})

    def _run(self, request: ToolCallRequest | ModelRequest) -> _Run:
        return self._collector.for_request(request, self._stages)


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
            run.record_tool_visible(seq, request, result)
            return result

    @override
    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        with self._collector.bind(self._run(request)) as run, run.execution() as seq:
            result = await handler(request)
            run.record_tool_visible(seq, request, result)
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
        run.record_tool_raw(request, result)
        return result

    @override
    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        run = self._run(request)
        result = await handler(request)
        run.record_tool_raw(request, result)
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
        self._run(request).record_model_physical(request)
        return handler(request)

    @override
    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelCallResult:
        self._run(request).record_model_physical(request)
        return await handler(request)


class KleeneCompactionObserver:
    """Marks compacted runs with ``COMPACTION_UNSUPPORTED`` until compaction verification is added."""

    def __init__(self, collector: DeerFlowKleeneCollector) -> None:
        self._collector = collector

    async def on_context_compacted(
        self,
        app_store: ExtensionData,
        task_store: ExtensionData,
        event: CompactionEvent,
    ) -> None:
        run = self._collector.for_compaction(task_store, event)
        if run is None:
            return
        run.record_coverage_gap(
            "COMPACTION_UNSUPPORTED",
            "Context compaction occurred; compaction-aware verification is not yet enabled, so PASS cannot be claimed.",
            details={
                "transform_kind": event.transform_kind,
                "compacted_message_count": event.compacted_message_count,
                "kept_message_count": event.kept_message_count,
                "run_id": run.run_id,
            },
        )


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
            return []

        observers = [observer for enabled, observer in self._observers if enabled]
        stages = frozenset(observer.placement.value for observer in observers)
        return [
            MiddlewarePlacement(observer(self._collector, stages), observer.placement, scope=AgentScope.LEAD)
            for observer in observers
        ]
