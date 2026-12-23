# Copyright (c) 2026 LingYi-Liang
# SPDX-License-Identifier: MIT

"""DeerFlow extension entrypoint for Kleene consistency verification."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from deerflow_extension_api import ExtensionInstall, ExtensionRegistry, extension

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


@extension(api="0.2.16", name="kleene")
def install(registry: ExtensionRegistry, config: Mapping[str, Any]) -> None:
    """Register a shared task router for the read-only observers."""
    if not _boolean(config.get("enabled", True)):
        return
    trace_path = config.get("trace_path")
    collector = DeerFlowKleeneCollector(
        trace_path=str(trace_path) if trace_path else None,
        allow_legacy_dangling_marker=_boolean(config.get("allow_legacy_dangling_marker", False)),
    )
    registry.task_lifecycle(collector)
    registry.middlewares(KleeneMiddlewareContributor(collector))
    registry.context_compaction_observer(KleeneCompactionObserver(collector))


_entry_point: ExtensionInstall = install
