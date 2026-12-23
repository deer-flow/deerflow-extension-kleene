# Copyright (c) 2026 LingYi-Liang
# SPDX-License-Identifier: MIT

"""Smoke tests for extension entrypoint registration and config gating."""

from __future__ import annotations

from pathlib import Path

from deerflow.extensions.registry import ExtensionRegistry

from deerflow_extension_kleene import install


def test_disabled_config_skips_registration() -> None:
    assert install(object(), {"enabled": False}) is None  # type: ignore[arg-type]


def test_enabled_config_registers_middleware_and_compaction_observer(tmp_path: Path) -> None:
    registry = ExtensionRegistry()
    with registry.attributed_to("deerflow-extension-kleene"):
        install(registry, {"enabled": True, "trace_path": str(tmp_path / "trace.jsonl")})
    loaded = registry.build()
    assert loaded.has_middleware_contributors is True
    assert len(loaded.context_compaction_observers) == 1
