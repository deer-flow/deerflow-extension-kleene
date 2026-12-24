# Copyright (c) 2026 LingYi-Liang
# SPDX-License-Identifier: MIT

"""Smoke tests for extension entrypoint registration and config gating."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import pytest
from deerflow_extension_api import ExtensionRegistry

from deerflow_extension_kleene import DeerFlowKleeneCollector, install


@pytest.mark.parametrize("disabled", [False, 0, "false", "0", "No", " OFF "])
def test_disabled_config_skips_registration(disabled: object) -> None:
    registry = Mock(spec=ExtensionRegistry)
    install(registry, {"enabled": disabled})
    assert not registry.method_calls


@pytest.mark.parametrize(
    ("config", "legacy"),
    [
        ({}, False),
        ({"enabled": "YES", "allow_legacy_dangling_marker": "false"}, False),
        ({"enabled": True, "allow_legacy_dangling_marker": "on"}, True),
    ],
)
def test_registration_and_defaults(tmp_path: Path, config: dict, legacy: bool) -> None:
    registry = Mock(spec=ExtensionRegistry)
    install(registry, {**config, "trace_path": str(tmp_path / "trace.jsonl")})
    registry.task_lifecycle.assert_called_once()
    registry.middlewares.assert_called_once()
    registry.context_compaction_observer.assert_called_once()
    collector = registry.task_lifecycle.call_args.args[0]
    assert isinstance(collector, DeerFlowKleeneCollector)
    assert collector.allow_legacy_dangling_marker is legacy
    assert not list(tmp_path.iterdir())


def test_invalid_boolean_is_rejected() -> None:
    with pytest.raises(ValueError, match="boolean"):
        install(Mock(spec=ExtensionRegistry), {"enabled": "maybe"})


def test_invalid_trace_path_regular_file_is_rejected_at_install(tmp_path: Path) -> None:
    bad_file = tmp_path / "not_a_dir"
    bad_file.write_text("occupied", encoding="utf-8")
    with pytest.raises(ValueError, match="trace_path"):
        install(Mock(spec=ExtensionRegistry), {"trace_path": str(bad_file)})


@pytest.mark.parametrize("leaf", ["run.jsonl", "traces"])
def test_existing_ancestor_file_is_rejected_at_install(tmp_path: Path, leaf):
    blocked = tmp_path / "file"
    blocked.write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="trace_path"):
        install(Mock(spec=ExtensionRegistry), {"trace_path": str(blocked / "missing" / leaf)})
    assert blocked.read_text(encoding="utf-8") == "keep"
