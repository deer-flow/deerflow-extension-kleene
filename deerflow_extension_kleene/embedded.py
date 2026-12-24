# Copyright (c) 2026 LingYi-Liang
# SPDX-License-Identifier: MIT

"""Application-side opt-in for the embedded host. Never imported by Gateway installation."""

from __future__ import annotations

import sys
from collections.abc import Generator, Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from kleene import (
    CoverageGap,
    EvidenceBundle,
    JsonlTraceSink,
    diagnose,
    format_diagnosis,
    resolve_language,
    write_jsonl,
)

from deerflow_extension_kleene import DeerFlowKleeneCollector, _boolean

_USE = "deerflow_extension_kleene:install"


class _SetupError(RuntimeError):
    """A setup problem that is safe to display without echoing the configuration."""

    def __init__(self, en: str, zh: str):
        super().__init__(zh if resolve_language() == "zh" else en)


def _notice(en: str, zh: str) -> None:
    try:
        print("Kleene · " + (zh if resolve_language() == "zh" else en), file=sys.stderr)
    except (OSError, ValueError):
        pass


def _publish(bundle: EvidenceBundle, target: Path) -> Path:
    """Write the entire snapshot before exposing a JSONL file. Reserve a unique destination."""
    directory = target.parent if target.suffix.lower() == ".jsonl" and not target.is_dir() else target
    directory.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=directory, suffix=".part", delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        write_jsonl(bundle, pending)
        path = JsonlTraceSink.reserve(target, framework="deerflow").path
        try:
            pending.replace(path)
        except OSError:
            path.unlink(missing_ok=True)
            raise
        return path
    finally:
        pending.unlink(missing_ok=True)


@dataclass
class _Turn:
    extensions: Any
    loaded: Any
    collector: DeerFlowKleeneCollector
    target: Path
    complete: bool = False
    fallback: bool = False

    def bind(self):
        return self.extensions.bind_agent_build_extensions(self.loaded)

    def observe(self, events):
        # DeerFlow can send metadata separately from text. Only the final AI
        # message matters. Never infer a failure from the wording of an answer.
        last = None
        fallbacks = set()
        ended = failed = False
        with closing(events):
            for event in events:
                ended = event.type == "end"
                failed |= event.type == "error"
                if event.type == "messages-tuple" and event.data.get("type") == "ai":
                    last = event.data.get("id") or ""
                    if (event.data.get("additional_kwargs") or {}).get("deerflow_error_fallback"):
                        fallbacks.add(last)
                yield event
        self.complete = ended and not failed
        self.fallback = last in fallbacks

    def finish(self) -> None:
        # Postprocessing cannot replace a response, exception, or process status.
        try:
            bundles = self.collector._end_embedded_turn(complete=self.complete)
            if not bundles:
                _notice(
                    "No trace captured. Check the host and plugin settings.", "未采集到轨迹，请检查宿主入口和插件设置。"
                )
            for b in bundles:
                if self.fallback:
                    b.coverage_gaps.append(CoverageGap("EMBEDDED_FALLBACK", "Host reported a model fallback."))
                path = _publish(b, self.target)
                _notice(f"Trace: {path}", f"轨迹文件 {path}")
                lang = self.collector.report_language
                if self.complete and lang:
                    text = format_diagnosis(diagnose(b, lang=lang))
                    with path.with_suffix(".report.txt").open("x", encoding="utf-8") as report:
                        report.write(text + "\n")
        except Exception as exc:
            _notice(
                f"Trace or report unavailable ({type(exc).__name__}).", f"无法保存轨迹或报告（{type(exc).__name__}）。"
            )


def _prepare(*, interactive: bool = False) -> _Turn:
    try:
        from deerflow import extensions
        from deerflow.config import get_app_config

        if (
            extensions.get_loaded_extensions() is not extensions.EMPTY_EXTENSIONS
            or extensions.get_agent_build_extensions() is not extensions.EMPTY_EXTENSIONS
        ):
            raise _SetupError(
                "Use a fresh client process with no active extension registry.",
                "当前进程已绑定扩展，请在新的独立进程中调用。",
            )
        entries = [item for item in get_app_config().plugins if item.use == _USE]
        if len(entries) != 1 or not entries[0].enabled:
            raise _SetupError(
                f"Configure exactly one enabled {_USE} entry under plugins in config.yaml.",
                f"请在 config.yaml 的 plugins 中仅配置一个已启用的 {_USE} 条目。",
            )
        settings = dict(entries[0].config)
        if not _boolean(settings.get("enabled", True)):
            raise _SetupError("Kleene is disabled in the plugin configuration.", "Kleene 插件已停用。")
        output = settings.get("trace_path")
        if not isinstance(output, str) or not output.strip() or "\0" in output:
            raise _SetupError(
                "Set plugins[].config.trace_path to a writable directory or JSONL file.",
                "请把 plugins[].config.trace_path 设为可写目录或 JSONL 文件。",
            )
        target = Path(output).absolute()
        # Validate the real path before invoking an application. Do not carry
        # host-access grants or a database prefix into this read-only session.
        settings["trace_path"] = str(target)
        spec = extensions.ExtensionSpec(use=_USE, config=settings, required=True)
        loaded, issues = extensions.load_extensions([spec])
        if issues or not loaded.has_middleware_contributors:
            raise _SetupError(
                "Cannot load Kleene. Check the extension API and configuration.",
                "无法载入 Kleene，请检查扩展 API 和配置。",
            )
        [(_, collector)] = loaded.task_lifecycle
        if not isinstance(collector, DeerFlowKleeneCollector):
            raise _SetupError("Unexpected Kleene task collector.", "Kleene 采集器不兼容。")
        # Only this private collector changes. A TUI can outlive the bounded
        # history, so retain its live sink. Publish one-shots on close.
        if not interactive:
            collector.trace_path = None
        return _Turn(extensions, loaded, collector, target)
    except _SetupError:
        raise
    except (ImportError, AttributeError):
        raise _SetupError(
            "Use a compatible DeerFlow backend with the 0.2 adapter installed.",
            "请使用安装了 0.2 适配器的兼容 DeerFlow 后端环境。",
        ) from None
    except Exception:
        raise _SetupError(
            "Check config.yaml and run python -m deerflow_extension_kleene doctor --config config.yaml.",
            "请检查配置并运行 python -m deerflow_extension_kleene doctor --config config.yaml。",
        ) from None


@contextmanager
def _client_turn(options) -> Iterator[tuple[_Turn, Any]]:
    if options.get("config_path") is not None:
        raise _SetupError(
            "Select DEER_FLOW_CONFIG_PATH before startup. config_path would change the process configuration.",
            "请在启动前设置 DEER_FLOW_CONFIG_PATH，传入 config_path 会改变整个进程的配置。",
        )
    turn = _prepare()
    from deerflow.client import DeerFlowClient

    # Keep chat()'s own accumulation logic and return type. Only this fresh
    # instance observes the stream used by both public entry points.
    class ObservedClient(DeerFlowClient):
        def stream(self, *args, **kwargs):
            return turn.observe(super().stream(*args, **kwargs))

    with turn.bind():
        client = ObservedClient(**options)
    try:
        yield turn, client
    except BaseException:
        turn.complete = False
        raise
    finally:
        turn.finish()


def chat_once(message: str, *, thread_id: str | None = None, **client_options: Any) -> str:
    with _client_turn(client_options) as (turn, client), turn.bind():
        return client.chat(message, thread_id=thread_id)


def stream_once(message: str, *, thread_id: str | None = None, **client_options: Any) -> Generator[Any, None, None]:
    with _client_turn(client_options) as (turn, client):
        with turn.bind():
            iterator = client.stream(message, thread_id=thread_id)
        try:
            while True:
                # A caller can resume or close a generator in a different context.
                with turn.bind():
                    event = next(iterator, None)
                if event is None:
                    break
                yield event
        finally:
            with turn.bind():
                iterator.close()


def _worker(argv: Sequence[str]) -> int:
    """Only the dedicated CLI child process may bind the process-wide TUI registry."""
    if not argv or argv[0] not in ("--print", "--json", "--cli", "--tui"):
        return 2
    interactive = argv[0] == "--tui"
    try:
        from deerflow.tui.cli import main

        turn = _prepare(interactive=interactive)
    except _SetupError as exc:
        _notice(str(exc), str(exc))
        return 2
    except ImportError:
        _notice("Use the Python environment of the DeerFlow backend.", "请在 DeerFlow 后端的 Python 环境中运行。")
        return 2
    if interactive:
        _notice(
            f"TUI traces only: {turn.target}. Use kleene diagnose after the turn.",
            f"TUI 仅写轨迹，目录或文件为 {turn.target}。请在任务结束后使用 kleene diagnose。",
        )
        registry = turn.extensions
        previous = registry.get_loaded_extensions()
        try:
            registry.set_loaded_extensions(turn.loaded)
            return main(list(argv))
        finally:
            registry.set_loaded_extensions(previous)
    try:
        with turn.bind():
            status = main(list(argv))
        turn.complete = status == 0
        return status
    finally:
        turn.finish()


if __name__ == "__main__":
    try:
        raise SystemExit(_worker(sys.argv[1:]))
    except KeyboardInterrupt:
        raise SystemExit(130) from None
