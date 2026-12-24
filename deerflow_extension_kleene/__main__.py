# Copyright (c) 2026 LingYi-Liang
# SPDX-License-Identifier: MIT

"""Check one operator configuration without starting a host or importing its other plugins."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml
from deerflow_extension_api import API_VERSION
from kleene import resolve_language

from deerflow_extension_kleene import _boolean, configured_collector, install

_USE = "deerflow_extension_kleene:install"
_HOST_FIELDS = {"use", "name", "package", "enabled", "required", "config", "host_access", "table_prefix"}
_SETTINGS = {
    "trace_path",
    "enabled",
    "report_language",
    "live_alerts",
    "require_sdk",
    "allow_legacy_dangling_marker",
    "observe_subagents",
    "observe_compaction",
    "require_summary_inputs",
}
_HELP = {
    "CONFIG_UNAVAILABLE": ("Cannot read the selected config.yaml.", "找不到或无法读取指定的 config.yaml。"),
    "INVALID_YAML": ("Check the YAML syntax and encoding.", "请检查 YAML 语法和文件编码。"),
    "DUPLICATE_KEY": ("Keep only one definition of each YAML key.", "YAML 存在重复键，请合并后再检查。"),
    "INVALID_PLUGINS": ("Expected a list under plugins.", "顶层 plugins 必须是列表。"),
    "INVALID_PLUGIN_ENTRY": (
        "Check the Kleene entry's field names, text values and enabled/required flags.",
        "请检查 Kleene 插件外层的字段名、文本值和 enabled、required 开关。",
    ),
    "UNRECOGNIZED_HOST_FIELD": (
        "Check additional plugin fields against the installed host version.",
        "插件条目有额外字段，请对照当前宿主版本核实。",
    ),
    "NOT_CONFIGURED": (
        "Add deerflow_extension_kleene:install to plugins.",
        "请在 plugins 中添加 deerflow_extension_kleene:install。",
    ),
    "DUPLICATE_PLUGIN": ("Keep one Kleene entry in plugins.", "请在 plugins 中只保留一个 Kleene 条目。"),
    "DISABLED": ("Check enabled on both the host entry and its config.", "检查插件条目与 config 内的 enabled 开关。"),
    "UNKNOWN_SETTING": ("Check the names of the Kleene settings.", "Kleene 配置中存在无法识别的选项，请核对拼写。"),
    "MISPLACED_SETTING": (
        "Move Kleene settings such as trace_path under the plugin's config key.",
        "请将 trace_path 等 Kleene 选项放在插件的 config 下。",
    ),
    "DYNAMIC_SETTING": (
        "The worker resolves $VARIABLE settings. Verify them there. This check does not read their values.",
        "含 $变量 的设置由工作进程解析，请在该进程核实。静态检查不会读取变量值。",
    ),
    "INVALID_SETTINGS": (
        "Check the trace path, language and alert thresholds.",
        "请核对轨迹路径、语言、开关及提醒阈值。",
    ),
    "NO_OUTPUT": (
        "In-memory only. Configure trace_path or report_language to see results.",
        "当前仅在内存记录。设置 trace_path 或 report_language 后才能看到结果。",
    ),
    "NO_FILE": (
        "No trace file. Check the host log for enabled messages.",
        "未指定轨迹文件，请在宿主日志中查看已开启的消息。",
    ),
    "INCOMPATIBLE_API": (
        "Use a compatible DeerFlow release. Keep its pinned API.",
        "请使用兼容的 DeerFlow 版本，保留宿主锁定的 API。",
    ),
    "RELATIVE_PATH": (
        "The path below assumes the current working directory. Use an absolute path for services.",
        "下方路径按当前工作目录计算。作为服务运行时建议使用绝对路径。",
    ),
    "SDK_HOOK_REQUIRED": (
        "Install the request hook on the actual model client.",
        "请在实际模型客户端上配置 SDK 发送钩子。",
    ),
    "CHECK_HOST_ENTRYPOINT": (
        "Use the Gateway or kleene deerflow --print. The ordinary DeerFlowClient does not load plugins itself.",
        "请使用 Gateway 或 kleene deerflow --print。普通 DeerFlowClient 不会自动加载插件。",
    ),
    "NO_REPORT": (
        "Raw trace only. Set report_language to auto for a report.",
        "仅写入轨迹。将 report_language 设置为 auto 即可生成报告。",
    ),
}


class _DuplicateKey(ValueError):
    pass


class _Loader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        names = [k.value for k, _ in node.value if isinstance(k, yaml.ScalarNode) and k.tag.endswith(":str")]
        if len(names) != len(set(names)):
            raise _DuplicateKey
        return super().construct_mapping(node, deep=deep)


def _host_flag(value: object) -> bool:
    # The host accepts additional short boolean spellings on its own fields.
    if isinstance(value, str):
        if value != value.strip():
            raise ValueError
        if value.lower() in {"y", "t", "n", "f"}:
            return value.lower() in {"y", "t"}
    return _boolean(value)


def _check(path: Path) -> dict:
    issues = []
    notes = []
    result = {"api": API_VERSION, "issues": issues, "notes": notes, "output": None, "trace_path": None}
    required = tuple(map(int, install.__deerflow_api__.split(".")))
    host = tuple(map(int, API_VERSION.split(".")))
    if host[:2] != required[:2] or host < required:
        issues.append("INCOMPATIBLE_API")
    try:
        data = yaml.load(path.read_text(encoding="utf-8-sig"), Loader=_Loader)
    except OSError:
        issues.append("CONFIG_UNAVAILABLE")
        return result
    except _DuplicateKey:
        issues.append("DUPLICATE_KEY")
        return result
    except (ValueError, TypeError, RecursionError, yaml.YAMLError):
        issues.append("INVALID_YAML")
        return result
    plugins = data.get("plugins", []) if isinstance(data, dict) else None
    if not isinstance(plugins, list) or not all(isinstance(p, dict) for p in plugins):
        issues.append("INVALID_PLUGINS")
        return result
    entries = [entry for entry in plugins if entry.get("use") == _USE]
    if len(entries) != 1:
        issues.append("DUPLICATE_PLUGIN" if entries else "NOT_CONFIGURED")
        return result
    item = entries[0]
    cfg = item.get("config", {})
    if item.keys() & (_SETTINGS - {"enabled"}):
        issues.append("MISPLACED_SETTING")
    if item.keys() - _HOST_FIELDS - _SETTINGS:
        # Only enforce the outer field list on host contracts tested here.
        if API_VERSION in {"0.2.9", "0.2.16"}:
            issues.append("INVALID_PLUGIN_ENTRY")
            return result
        notes.append("UNRECOGNIZED_HOST_FIELD")
    try:
        if not isinstance(cfg, dict):
            raise ValueError
        # DeerFlow expands $NAME in the worker. An operator's shell can have a
        # different environment. Never display a placeholder as a resolved path.
        settings = [*item.values(), *cfg.values()]
        if isinstance(cfg.get("live_alerts"), dict):
            settings.extend(cfg["live_alerts"].values())
        if any(isinstance(v, str) and v.startswith("$") for v in settings):
            issues.append("DYNAMIC_SETTING")
            return result
        try:
            enabled = _host_flag(item.get("enabled", True))
            _host_flag(item.get("required", False))
            if any(
                item.get(k) is not None and not isinstance(item[k], str) for k in ("name", "package", "table_prefix")
            ):
                raise ValueError
            if item.get("table_prefix") == "" or not isinstance(item.get("host_access", {}), dict):
                raise ValueError
        except ValueError:
            issues.append("INVALID_PLUGIN_ENTRY")
            return result
        if not enabled or not _boolean(cfg.get("enabled", True)):
            issues.append("DISABLED")
            return result
        if cfg.keys() - _SETTINGS:
            issues.append("UNKNOWN_SETTING")
        c = configured_collector(cfg)
        if API_VERSION == "0.2.9":
            notes.append("CHECK_HOST_ENTRYPOINT")
        if c.require_sdk:
            notes.append("SDK_HOOK_REQUIRED")
        if c.trace_path is not None:
            result["output"] = "trace_and_report" if c.report_language else "trace"
            result["trace_path"] = str(c.trace_path.absolute())
            if not c.trace_path.is_absolute():
                notes.append("RELATIVE_PATH")
            if not c.report_language:
                notes.append("NO_REPORT")
        elif c.report_language or c.alerts:
            result["output"] = "logs"
            notes.append("NO_FILE")
        else:
            result["output"] = "memory"
            issues.append("NO_OUTPUT")
    except (ValueError, TypeError, OSError, RecursionError):
        issues.append("INVALID_SETTINGS")
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Read-only Kleene configuration check for DeerFlow")
    parser.add_argument("command", choices=("doctor",))
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument("--lang", choices=("auto", "en", "zh"), default="auto")
    args = parser.parse_args(argv)
    zh = resolve_language(args.lang) == "zh"
    check = _check(args.config)
    check["status"] = "CHECK" if check["issues"] else "READY"
    if args.format == "json":
        print(json.dumps(check, ensure_ascii=False, indent=2))
    else:
        print(f"{check['status']} · DeerFlow API {API_VERSION}")
        print(
            "仅检查本地配置。请用实际任务轨迹核实加载与采集。"
            if zh
            else "Local configuration only. Verify collection with a real task trace."
        )
        if check["trace_path"]:
            print("trace_path", check["trace_path"])
        for code in check["issues"] + check["notes"]:
            print(code, _HELP[code][zh])
    return 2 if check["issues"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
