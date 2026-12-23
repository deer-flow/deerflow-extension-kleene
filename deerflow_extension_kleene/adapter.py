# Copyright (c) 2026 LingYi-Liang
# SPDX-License-Identifier: MIT

"""DeerFlow adapter for Kleene using ONLY the public ``deerflow_extension_api`` contract.

Guarantees:
1. ZERO imports from private ``deerflow.*`` modules.
2. ZERO mutations to ``ToolCallRequest``, ``ToolMessage``, or ``ModelRequest``.
3. Correlates ``TOOL_VISIBLE`` <-> ``TOOL_RAW`` and ``MODEL_LOGICAL`` <-> ``MODEL_PHYSICAL``
   via ``contextvars.ContextVar`` (safe under concurrent tool calls and retries).
4. Enforces three-valued safety: until compaction-aware verification and subagent
   isolation are implemented, observing context compaction or ``AgentScope.SUBAGENT``
   records an explicit ``CoverageGap`` so incomplete runs return ``UNKNOWN`` rather
   than a misleading ``PASS``.
"""

from __future__ import annotations

import itertools
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, override

from deerflow_extension_api import (
    AgentBuildContext,
    AgentScope,
    CompactionEvent,
    ContentKind,
    ExtensionData,
    MiddlewarePlacement,
    Placement,
    read_provenance,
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
from langgraph.types import Command

# Read defensively as a plain dict key so the extension never imports harness internals.
_DEERFLOW_TOOL_TRANSFORMS_KEY = "deerflow_tool_transforms"
_DANGLING_PLACEHOLDER_PREFIXES = (
    "[Tool call was interrupted",
    "[Tool call could not be executed",
    "[write_file failed before execution",
)

_ACTIVE_EXEC_SEQ: ContextVar[int | None] = ContextVar("kleene_df_exec_seq", default=None)
_ACTIVE_LOGICAL_CALL: ContextVar[tuple[int, list[int]] | None] = ContextVar("kleene_df_logical_call", default=None)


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


def _extract_tool_messages(result: ToolMessage | Command) -> list[ToolMessage]:
    if isinstance(result, ToolMessage):
        return [result]
    if isinstance(result, Command) and isinstance(result.update, dict):
        msgs = result.update.get("messages")
        if isinstance(msgs, list):
            return [m for m in msgs if isinstance(m, ToolMessage)]
    return []


def _extract_tool_call_meta(request: ToolCallRequest) -> tuple[str, str, str]:
    tc = getattr(request, "tool_call", None)
    if isinstance(tc, dict):
        tc_id = str(tc.get("id") or "")
        name = str(tc.get("name") or "")
        args = tc.get("args", {})
    else:
        tc_id, name, args = "", "", {}
    return tc_id, name, canonical_json_sha256(args if isinstance(args, dict) else {})


@dataclass
class DeerFlowKleeneCollector:
    """Read-only evidence collector driven by DeerFlow public extension hooks."""

    run_id: str = "deerflow-run"
    caller: str = "lead"
    trace_path: str | Path | None = None
    allow_legacy_dangling_marker: bool = True
    bundle: EvidenceBundle = field(default_factory=lambda: EvidenceBundle(framework="deerflow"))
    _sink: JsonlTraceSink | None = field(default=None, init=False, repr=False)
    _meta_flushed: bool = field(default=False, init=False, repr=False)
    _exec_counter: itertools.count[int] = field(default_factory=lambda: itertools.count(1), init=False, repr=False)
    _logical_counter: itertools.count[int] = field(default_factory=lambda: itertools.count(1), init=False, repr=False)

    def __post_init__(self) -> None:
        if self.trace_path is not None:
            self._sink = JsonlTraceSink(self.trace_path, framework="deerflow")

    def mark_mounted_stages(self, stages: set[str]) -> None:
        self.bundle.mounted_stages.update(stages)
        if self._sink is not None and not self._meta_flushed:
            self._sink.write_meta(self.bundle.mounted_stages)
            self._meta_flushed = True

    def record_coverage_gap(self, code: str, message: str, *, details: dict[str, Any] | None = None) -> None:
        gap = CoverageGap(code=code, message=message, details=dict(details or {}))
        self.bundle.coverage_gaps.append(gap)
        if self._sink is not None:
            self._sink.write_coverage_gap(gap)

    def next_exec_seq(self) -> int:
        return next(self._exec_counter)

    def next_logical_call(self) -> int:
        return next(self._logical_counter)

    def is_synthetic_dangling_placeholder(self, msg: ToolMessage) -> bool:
        prov = read_provenance(msg)
        if prov is not None and prov.content_kind == ContentKind.MIDDLEWARE_INJECTION:
            return True
        if self.allow_legacy_dangling_marker:
            if getattr(msg, "status", None) == "error" and isinstance(msg.content, str):
                if any(msg.content.startswith(prefix) for prefix in _DANGLING_PLACEHOLDER_PREFIXES):
                    return True
        return False

    def record_tool_raw(self, seq: int, request: ToolCallRequest, result: ToolMessage | Command) -> None:
        tc_id, name, args_hash = _extract_tool_call_meta(request)
        tool_msgs = _extract_tool_messages(result)
        if not tool_msgs:
            return
        msg = tool_msgs[0]
        rec = ToolRawRecord(
            run_id=self.run_id,
            caller=self.caller,
            exec_seq=seq,
            tool_call_id=str(msg.tool_call_id or tc_id),
            tool_name=str(msg.name or name),
            args_sha256=args_hash,
            raw_sha256=content_sha256(msg.content),
            status=str(getattr(msg, "status", None) or "success"),
        )
        self.bundle.tool_raw.append(rec)
        if self._sink is not None:
            self._sink.write_tool_raw(rec)

    def record_tool_visible(self, seq: int, request: ToolCallRequest, result: ToolMessage | Command) -> None:
        tc_id, name, _ = _extract_tool_call_meta(request)
        tool_msgs = _extract_tool_messages(result)
        if not tool_msgs:
            return
        msg = tool_msgs[0]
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
        self.bundle.tool_visible.append(rec)
        if self._sink is not None:
            self._sink.write_tool_visible(rec)

    def record_model_physical(self, logical_call: int, attempt: int, request: ModelRequest) -> None:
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
                        is_interrupted_placeholder=self.is_synthetic_dangling_placeholder(msg),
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
        self.bundle.model_physical.append(rec)
        if self._sink is not None:
            self._sink.write_model_physical(rec)

    def verify(self) -> VerificationReport:
        return KleeneVerifier().verify(self.bundle)


class ToolVisibleObserverMiddleware(AgentMiddleware[AgentState]):
    def __init__(self, collector: DeerFlowKleeneCollector) -> None:
        super().__init__()
        self._collector = collector

    @override
    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        seq = self._collector.next_exec_seq()
        token = _ACTIVE_EXEC_SEQ.set(seq)
        try:
            result = handler(request)
            self._collector.record_tool_visible(seq, request, result)
            return result
        finally:
            _ACTIVE_EXEC_SEQ.reset(token)

    @override
    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        seq = self._collector.next_exec_seq()
        token = _ACTIVE_EXEC_SEQ.set(seq)
        try:
            result = await handler(request)
            self._collector.record_tool_visible(seq, request, result)
            return result
        finally:
            _ACTIVE_EXEC_SEQ.reset(token)


class ToolRawObserverMiddleware(AgentMiddleware[AgentState]):
    def __init__(self, collector: DeerFlowKleeneCollector) -> None:
        super().__init__()
        self._collector = collector

    @override
    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        seq = _ACTIVE_EXEC_SEQ.get()
        if seq is None:
            seq = self._collector.next_exec_seq()
        result = handler(request)
        self._collector.record_tool_raw(seq, request, result)
        return result

    @override
    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        seq = _ACTIVE_EXEC_SEQ.get()
        if seq is None:
            seq = self._collector.next_exec_seq()
        result = await handler(request)
        self._collector.record_tool_raw(seq, request, result)
        return result


class ModelLogicalObserverMiddleware(AgentMiddleware[AgentState]):
    def __init__(self, collector: DeerFlowKleeneCollector) -> None:
        super().__init__()
        self._collector = collector

    @override
    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelCallResult:
        logical_call = self._collector.next_logical_call()
        token = _ACTIVE_LOGICAL_CALL.set((logical_call, [0]))
        try:
            return handler(request)
        finally:
            _ACTIVE_LOGICAL_CALL.reset(token)

    @override
    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelCallResult:
        logical_call = self._collector.next_logical_call()
        token = _ACTIVE_LOGICAL_CALL.set((logical_call, [0]))
        try:
            return await handler(request)
        finally:
            _ACTIVE_LOGICAL_CALL.reset(token)


class ModelPhysicalObserverMiddleware(AgentMiddleware[AgentState]):
    def __init__(self, collector: DeerFlowKleeneCollector) -> None:
        super().__init__()
        self._collector = collector

    @override
    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelCallResult:
        ctx = _ACTIVE_LOGICAL_CALL.get()
        if ctx is None:
            logical_call = self._collector.next_logical_call()
            attempt = 1
        else:
            logical_call, counter = ctx
            counter[0] += 1
            attempt = counter[0]
        self._collector.record_model_physical(logical_call, attempt, request)
        return handler(request)

    @override
    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelCallResult:
        ctx = _ACTIVE_LOGICAL_CALL.get()
        if ctx is None:
            logical_call = self._collector.next_logical_call()
            attempt = 1
        else:
            logical_call, counter = ctx
            counter[0] += 1
            attempt = counter[0]
        self._collector.record_model_physical(logical_call, attempt, request)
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
        del app_store, task_store
        self._collector.record_coverage_gap(
            "COMPACTION_UNSUPPORTED",
            "Context compaction occurred; compaction-aware verification is not yet enabled, so PASS cannot be claimed.",
            details={
                "transform_kind": event.transform_kind,
                "compacted_message_count": event.compacted_message_count,
                "kept_message_count": event.kept_message_count,
                "run_id": event.run_id,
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
        self._mount_tool_raw = mount_tool_raw
        self._mount_tool_visible = mount_tool_visible
        self._mount_model_logical = mount_model_logical
        self._mount_model_physical = mount_model_physical

    def contribute_middlewares(self, app_store: Any, ctx: AgentBuildContext) -> list[MiddlewarePlacement]:
        del app_store
        if ctx.scope == AgentScope.SUBAGENT:
            # Record explicit coverage gap so subagent runs cannot yield a misleading PASS
            # before per-subagent isolation is implemented.
            self._collector.record_coverage_gap(
                "SUBAGENT_UNSUPPORTED",
                "Subagent scope observed before subagent isolation is supported; verdict downgraded to UNKNOWN.",
                details={"agent_name": ctx.agent_name},
            )
            return []

        placements: list[MiddlewarePlacement] = []
        stages: set[str] = set()
        if self._mount_tool_visible:
            stages.add("tool_visible")
            placements.append(
                MiddlewarePlacement(
                    ToolVisibleObserverMiddleware(self._collector),
                    Placement.TOOL_VISIBLE,
                    scope=AgentScope.LEAD,
                )
            )
        if self._mount_tool_raw:
            stages.add("tool_raw")
            placements.append(
                MiddlewarePlacement(
                    ToolRawObserverMiddleware(self._collector),
                    Placement.TOOL_RAW,
                    scope=AgentScope.LEAD,
                )
            )
        if self._mount_model_logical:
            stages.add("model_logical")
            placements.append(
                MiddlewarePlacement(
                    ModelLogicalObserverMiddleware(self._collector),
                    Placement.MODEL_LOGICAL,
                    scope=AgentScope.LEAD,
                )
            )
        if self._mount_model_physical:
            stages.add("model_physical")
            placements.append(
                MiddlewarePlacement(
                    ModelPhysicalObserverMiddleware(self._collector),
                    Placement.MODEL_PHYSICAL,
                    scope=AgentScope.LEAD,
                )
            )
        self._collector.mark_mounted_stages(stages)
        return placements
