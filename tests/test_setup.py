"""An installed extension can be disabled, unregistered or silently collecting in memory."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from deerflow_extension_api import API_VERSION


def smoke(tmp_path: Path, capsys, text, rc=2, lang="en"):
    from deerflow_extension_kleene.__main__ import main

    source = tmp_path / "config.yaml"
    source.write_text("private_key: should-never-echo\n" + text, encoding="utf-8")
    snapshot = source.read_bytes()
    assert main(["doctor", "--config", str(source), "--format", "json", "--lang", lang]) == rc
    assert source.read_bytes() == snapshot
    result = capsys.readouterr()
    assert "should-never-echo" not in result.out + result.err
    data = json.loads(result.out)
    assert data["api"] == API_VERSION
    return data


ROOT = "plugins:\n  - use: deerflow_extension_kleene:install\n"


@pytest.mark.parametrize(
    "text,code",
    [
        ("plugins: []", "NOT_CONFIGURED"),
        (ROOT + "    enabled: false", "DISABLED"),
        (ROOT + "    config:\n      enabled: false", "DISABLED"),
        (ROOT + "    config: {}", "NO_OUTPUT"),
        (ROOT + "    config:\n      trace_path: false", "INVALID_SETTINGS"),
        (ROOT + "    config:\n      report_language: invalid", "INVALID_SETTINGS"),
        (ROOT + "    config:\n      trace_paths: unused", "UNKNOWN_SETTING"),
        (ROOT + "    config:\n      live_alerts: 5", "INVALID_SETTINGS"),
        (ROOT + "    config:\n      trace_path: '   '", "INVALID_SETTINGS"),
        (ROOT + ROOT, "DUPLICATE_KEY"),
        (ROOT + "  - use: deerflow_extension_kleene:install", "DUPLICATE_PLUGIN"),
        ("plugins: [", "INVALID_YAML"),
        ("plugins: not-a-list", "INVALID_PLUGINS"),
        ("plugins:\n  - use: unrelated_plugin:install", "NOT_CONFIGURED"),
    ],
)
def test_setup_catches_common_install_failures(text, code, tmp_path, capsys):
    data = smoke(tmp_path, capsys, text)
    assert data["status"] == "CHECK" and code in data["issues"]


def test_setup_describes_relative_output_without_side_effects(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    text = ROOT + "    config:\n      trace_path: 记录 2/\n      report_language: auto\n      require_sdk: true\n"
    data = smoke(tmp_path, capsys, text, 0, lang="zh")
    assert data["status"] == "READY"
    assert data["output"] == "trace_and_report"
    assert "RELATIVE_PATH" in data["notes"] and "SDK_HOOK_REQUIRED" in data["notes"]
    assert not (tmp_path / "记录 2").exists()
    from deerflow_extension_kleene.__main__ import main

    assert main(["doctor", "--config", "config.yaml", "--lang", "zh"]) == 0
    captured = capsys.readouterr().out
    assert "实际" in captured and "记录 2" in captured and "should-never-echo" not in captured


def test_setup_checks_log_only_and_does_not_import_other_plugins(tmp_path, capsys):
    data = smoke(tmp_path, capsys, ROOT + "    config:\n      report_language: en\n  - use: unavailable:install", 0)
    assert data["output"] == "logs" and "NO_FILE" in data["notes"]


def test_doctor_catches_a_setting_pasted_outside_the_config_block(tmp_path, capsys):
    from deerflow.extensions.loader import ExtensionSpec

    with pytest.raises(ValueError, match="trace_path"):
        ExtensionSpec(use="deerflow_extension_kleene:install", config={"report_language": "auto"}, trace_path="runs/")
    text = ROOT + "    trace_path: runs/\n    config:\n      report_language: auto"
    assert "MISPLACED_SETTING" in smoke(tmp_path, capsys, text)["issues"]


@pytest.mark.parametrize(
    "field",
    ["required: maybe", "name: [bad]", "package: 42", "table_prefix: ''", "host_access: false"],
)
def test_doctor_rejects_an_invalid_host_entry_even_with_valid_settings(tmp_path, capsys, field):
    import yaml
    from deerflow.extensions.loader import ExtensionSpec

    text = ROOT + f"    {field}\n    config:\n      report_language: auto"
    with pytest.raises(ValueError):
        ExtensionSpec(**yaml.safe_load(text)["plugins"][0])
    assert "INVALID_PLUGIN_ENTRY" in smoke(tmp_path, capsys, text)["issues"]


def test_host_entry_types_and_worker_variables(tmp_path, capsys):
    import yaml
    from deerflow.extensions.loader import ExtensionSpec

    text = ROOT + "    name: kleene\n    required: 'n'\n    enabled: 'y'\n    config:\n      report_language: auto"
    assert ExtensionSpec(**yaml.safe_load(text)["plugins"][0]).enabled
    assert smoke(tmp_path, capsys, text, 0)["status"] == "READY"
    dynamic = text.replace("'n'", "$REQUIRED")
    assert smoke(tmp_path, capsys, dynamic)["issues"] == ["DYNAMIC_SETTING"]


@pytest.mark.parametrize("version", ["0.2.9", "0.2.16", "0.2.17"])
def test_doctor_enforces_field_list_only_on_known_hosts(tmp_path, capsys, monkeypatch, version):
    from deerflow.extensions.loader import ExtensionSpec

    from deerflow_extension_kleene import __main__ as app

    monkeypatch.setattr(app, "API_VERSION", version)
    source = tmp_path / "config.yaml"
    source.write_text(ROOT + "    enable: false\n    config:\n      report_language: auto", encoding="utf8")
    if API_VERSION in {"0.2.9", "0.2.16"}:
        with pytest.raises(ValueError, match="enable"):
            ExtensionSpec(use="deerflow_extension_kleene:install", enable=False)
    rc = app.main(["doctor", "--config", str(source), "--format", "json"])
    data = json.loads(capsys.readouterr().out)
    if version == "0.2.17":
        assert rc == 0 and "UNRECOGNIZED_HOST_FIELD" in data["notes"]
    else:
        assert rc == 2 and "INVALID_PLUGIN_ENTRY" in data["issues"]


@pytest.mark.parametrize("present", [True, False])
def test_doctor_never_treats_a_host_variable_as_a_literal_directory(tmp_path, capsys, monkeypatch, present):
    from deerflow.config.app_config import AppConfig

    if present:
        monkeypatch.setenv("KLEENE_SAMPLE_PATH", "should-never-echo")
        assert AppConfig.resolve_env_variables("$KLEENE_SAMPLE_PATH") == "should-never-echo"
    else:
        monkeypatch.delenv("KLEENE_SAMPLE_PATH", raising=False)
        with pytest.raises(ValueError, match="KLEENE_SAMPLE_PATH"):
            AppConfig.resolve_env_variables("$KLEENE_SAMPLE_PATH")
    data = smoke(tmp_path, capsys, ROOT + "    config:\n      trace_path: $KLEENE_SAMPLE_PATH")
    assert data["trace_path"] is None and "DYNAMIC_SETTING" in data["issues"]


def test_an_unrelated_variable_is_outside_this_check(tmp_path, capsys):
    text = "models: [{api_key: $UNRELATED}]\n" + ROOT + "    config:\n      report_language: auto"
    assert smoke(tmp_path, capsys, text, 0)["status"] == "READY"


def test_stable_doctor_distinguishes_configuration_from_embedded_collection(tmp_path, capsys, monkeypatch):
    from deerflow_extension_kleene import __main__ as app

    monkeypatch.setattr(app, "API_VERSION", "0.2.9")
    cfg = ROOT + "    config:\n      trace_path: runs/"
    source = tmp_path / "config.yaml"
    source.write_text(cfg, encoding="utf8")
    assert app.main(["doctor", "--config", str(source), "--format", "json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["api"] == "0.2.9" and data["status"] == "READY"
    assert "CHECK_HOST_ENTRYPOINT" in data["notes"]
    for lang in ("en", "zh"):
        assert app.main(["doctor", "--config", str(tmp_path / "config.yaml"), "--lang", lang]) == 0
        note = capsys.readouterr().out
        assert "Gateway" in note and "DeerFlowClient" in note


def test_setup_handles_absent_config_and_incompatible_api(tmp_path, capsys, monkeypatch):
    from deerflow_extension_kleene import __main__ as app

    assert app.main(["doctor", "--config", str(tmp_path / "none"), "--format", "json"]) == 2
    assert "CONFIG_UNAVAILABLE" in json.loads(capsys.readouterr().out)["issues"]
    monkeypatch.setattr(app, "API_VERSION", "0.2.8")
    config = tmp_path / "config.yaml"
    config.write_text(ROOT + "    config:\n      report_language: en", encoding="utf8")
    assert app.main(["doctor", "--config", str(config), "--format", "json"]) == 2
    assert "INCOMPATIBLE_API" in json.loads(capsys.readouterr().out)["issues"]


@pytest.mark.parametrize("path", [False, True, 1, {}, [], "   ", ""])
def test_plugin_rejects_non_paths_without_creating_directories(tmp_path, path, monkeypatch):
    from unittest.mock import Mock

    from deerflow_extension_kleene import install

    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError):
        install(Mock(), {"trace_path": path})
    assert not list(tmp_path.iterdir())
