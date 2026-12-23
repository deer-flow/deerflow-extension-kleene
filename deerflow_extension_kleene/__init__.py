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


@extension(api="0.2.16", name="kleene")
def install(registry: ExtensionRegistry, config: Mapping[str, Any]) -> None:
    """Register read-only Kleene middleware and compaction observers on DeerFlow."""
    if config.get("enabled", True) is False:
        return
    trace_path = config.get("trace_path")
    allow_legacy = bool(config.get("allow_legacy_dangling_marker", True))
    collector = DeerFlowKleeneCollector(
        trace_path=str(trace_path) if trace_path else None,
        allow_legacy_dangling_marker=allow_legacy,
    )
    registry.middlewares(KleeneMiddlewareContributor(collector))
    registry.context_compaction_observer(KleeneCompactionObserver(collector))


_entry_point: ExtensionInstall = install
