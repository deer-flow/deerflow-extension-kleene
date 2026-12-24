# Copyright (c) 2026 LingYi-Liang
# SPDX-License-Identifier: MIT

"""DeerFlow extension entrypoint for Kleene consistency verification."""

from __future__ import annotations

from collections.abc import Mapping
from os import PathLike
from typing import Any

from deerflow_extension_api import ExtensionInstall, ExtensionRegistry, extension
from kleene import LiveAlerts

from deerflow_extension_kleene.adapter import (
    DeerFlowKleeneCollector,
    KleeneCompactionObserver,
    KleeneMiddlewareContributor,
)

__all__ = [
    "DeerFlowKleeneCollector",
    "KleeneCompactionObserver",
    "KleeneMiddlewareContributor",
    "install",
]


def _boolean(value: object) -> bool:
    if isinstance(value, str):
        value = value.strip().lower()
    if value in (False, "false", "0", "no", "off"):
        return False
    if value in (True, "true", "1", "yes", "on"):
        return True
    raise ValueError(f"Expected a boolean setting, got {value!r}")


def _alerts(settings: object, language: str | None) -> LiveAlerts | None:
    if settings is False:
        return None
    if settings is True:
        settings = {}
    if not isinstance(settings, Mapping) or settings.keys() - {"attempts", "repeat", "input_budget"}:
        raise ValueError("live_alerts expects a boolean or settings for repeat, attempts and input_budget")
    try:
        return LiveAlerts(**settings, lang=language or "auto")
    except ValueError as exc:
        raise ValueError(f"Invalid live_alerts settings: {exc}") from exc


def configured_collector(config: Mapping[str, Any]) -> DeerFlowKleeneCollector:
    """Validate settings without mounting hooks or writing a trace."""
    trace_path = config.get("trace_path")
    if trace_path is not None and (
        not isinstance(trace_path, (str, PathLike)) or not str(trace_path).strip() or "\0" in str(trace_path)
    ):
        raise ValueError("trace_path must be a non-empty path")
    collector = DeerFlowKleeneCollector(
        trace_path=str(trace_path) if trace_path else None,
        allow_legacy_dangling_marker=_boolean(config.get("allow_legacy_dangling_marker", False)),
        report_language=config.get("report_language"),
        require_sdk=_boolean(config.get("require_sdk", False)),
        observe_subagents=_boolean(config.get("observe_subagents", True)),
        observe_compaction=_boolean(config.get("observe_compaction", False)),
        require_summary_inputs=_boolean(config.get("require_summary_inputs", False)),
    )
    # Validate the shared report language before attributing any error to alert thresholds.
    collector.alerts = _alerts(config.get("live_alerts", False), collector.report_language)
    return collector


@extension(api="0.2.9", name="kleene")
def install(registry: ExtensionRegistry, config: Mapping[str, Any]) -> None:
    """Register a shared task router for the read-only observers."""
    if not _boolean(config.get("enabled", True)):
        return
    collector = configured_collector(config)
    registry.task_lifecycle(collector)
    registry.middlewares(KleeneMiddlewareContributor(collector))
    compaction = KleeneCompactionObserver(collector)
    registry.context_compaction_observer(compaction)
    if collector.observe_compaction:
        registry.system_model_observer(compaction)


_entry_point: ExtensionInstall = install
