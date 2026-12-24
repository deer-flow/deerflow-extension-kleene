# deerflow-extension-kleene

[Kleene](https://github.com/LingYi-Liang/kleene) checks whether a tool result reaches the model with the right call ID, name, arguments and declared transformations. The extension observes `TOOL_RAW`, `TOOL_VISIBLE`, `MODEL_LOGICAL` and `MODEL_PHYSICAL` through the public `deerflow-extension-api>=0.2.9,<0.3` contract. It leaves requests and messages untouched.

Version 0.2 requires Kleene 0.2. By default the last observation is the model interface. Optionally compare the SDK's serialized text tool calls and results before transport. Neither observation establishes server receipt or answer quality.

## Interpreting PASS

**PASS covers only the consistency of observed tool handoffs.** Kleene does not assess tool choice, data accuracy, answer quality or task success. A tool can return a stale value or a legitimate error and the runtime can deliver it faithfully.

For example, a build service can report a stale status. If that status reaches the correct call unchanged, the handoff can pass. If an older result silently replaces the current one in transit, the mismatch fails.

The report shows the lead task outcome separately. `PASS` and `Host task · failed` can both be correct. Older traces may have no recorded outcome. Check the SDK coverage line before relying on pre-transport verification. Missing child evidence and unsupported compaction produce UNKNOWN unless a violation is proven.

## Installation

DeerFlow v2.2.0 pins extension API 0.2.9. Keep the host's pin. The adapter also runs on hosts with API 0.2.16.

Use a trusted local checkout of this extension at version 0.2.0. The extension manager resolves `kleene>=0.2,<0.3` from your configured package index. The core is published separately on [PyPI](https://pypi.org/project/kleene/0.2.0/).

Run from the DeerFlow checkout, replacing the example directory with an absolute path you trust.

```sh
uv run --project backend --no-sync deerflow extensions install /absolute/path/deerflow-extension-kleene --yes
uv run --project backend --no-sync deerflow extensions list --json
```

The command accepts a local source directory, not a wheel filename. The host may resolve other dependencies through its normal index. To update a managed copy, run `deerflow extensions upgrade /absolute/path/deerflow-extension-kleene --yes` in the same environment. To pause or remove it use `deerflow extensions disable kleene` or `deerflow extensions remove kleene`. A local trace directory is application data and is managed separately.

## Configuration

On DeerFlow v2.2.0, restart the Gateway after configuration changes. Its startup loads `plugins` and its worker sends task notifications. For embedded clients and terminal sessions, use the [explicit entry points](#embedded-client-and-terminal).

The manager creates an entry with empty settings. Edit its `config` block in the selected `config.yaml`. For a manual install, add one entry to the existing `plugins` list. Never duplicate the list or the extension. The default configuration does not write a file.

```yaml
plugins:
  - use: deerflow_extension_kleene:install
    config:
      enabled: true
      trace_path: ./kleene-traces/
      report_language: auto
      observe_subagents: true
      observe_compaction: true
      require_summary_inputs: false
      allow_legacy_dangling_marker: false
      live_alerts:
        repeat: 3
        attempts: 3
        input_budget: 50000
      require_sdk: false
```

Check from the same Python environment and working directory as the worker. The check reads the selected configuration and does not import other plugins or edit the file.

```sh
uv run --directory backend --no-sync python -m deerflow_extension_kleene doctor --config ../config.yaml
```

This example assumes the worker starts in `backend`. If the worker starts elsewhere, run the check in its working directory or configure an absolute output path.

`READY` checks the local settings only. `NO_OUTPUT` means the collector is memory-only. `MISPLACED_SETTING` means a setting such as `trace_path` belongs under `config`. For `$VARIABLE` settings the check returns `DYNAMIC_SETTING` without reading the worker's environment. Verify their values in the worker. Use an absolute path for service deployments. Apply configuration changes on the next host startup, then run a tool task and verify its actual observations with `kleene doctor /path/to/run.jsonl --require tools`.

- `enabled` defaults to true. Use YAML booleans for flags. Invalid options for live thresholds raise a configuration error.
- `live_alerts` defaults to false. Set it to true for three-cycle and third-attempt warnings, or use the mapping above. The input budget is optional and counts reported input tokens including cache reads. Each task gets independent counters. The monitor writes local warnings and never cancels, retries or edits a task.
- `require_sdk` defaults to false. Only enable it after installing the matching request hook on a dedicated client. It makes missing SDK evidence inconclusive. It does not intercept network traffic or change host clients.
- `observe_subagents` defaults to true. Each child has independent tool, request, retry and usage records. The child terminal observer reads the final state. Disable this setting to keep only the parent checks and an explicit gap.
- `observe_compaction` defaults to false. Enabling it adds a read-only pre-model observation and registers a system-model observer. Use `require_summary_inputs: true` to also require the selected text inputs to be independently matched. This implies compaction capture. State hooks add graph steps, so check any manually set recursion limit.
- `report_language` is opt-in. Use `auto` for automatic selection at lead-task stop or `en` or `zh` for English or Simplified Chinese. Omit the setting to keep collection only. Unused tasks do not produce reports.
- Auto checks the host's named time zone, honoring `TZ` first. Multilingual or unknown zones fall back to the host's language preference and finally English. In containers, settings can differ from your desktop. Late notifications keep the original language. Each new run resolves it independently.
- A directory receives one `<uuid>.jsonl` per observed execution and a matching `<uuid>.report.txt` when reporting is enabled. A new path ending in `.jsonl` is used as written for the first execution. If it already exists, the extension creates a unique sibling. Existing report files are never claimed. Late compaction notifications refresh the original task's unedited report.
- Omit `trace_path` to keep evidence in memory. With reporting enabled, the extension logs PASS at INFO and other verdicts at WARNING. Reports contain tool names, IDs and diagnostic metadata. Use opaque IDs and set appropriate log retention.
- By default, only a `MIDDLEWARE_INJECTION` provenance stamp identifies a synthetic placeholder. DeerFlow `18113de7` also produces unstamped dangling-tool messages. Set `allow_legacy_dangling_marker: true` only if you need to recognize those legacy English error prefixes. A real tool error can have the same prefix.

## Embedded client and terminal

Use the same backend interpreter, with both 0.2 packages installed, one enabled Kleene entry and a writable `trace_path`.

```sh
kleene deerflow --print "List the files in this workspace."
kleene deerflow --json "Summarize the project structure."
```

```python
from contextlib import closing
from kleene.deerflow import chat_once, stream_once

answer = chat_once("List the files in this workspace.")
with closing(stream_once("Summarize the project structure.")) as events:
    for event in events:
        print(event.type)
```

The opt-in launcher uses exported host APIs separately from Gateway installation. Ordinary `DeerFlowClient` and `deerflow` remain unchanged. Only the Kleene plugin is activated. Other configured tools and middleware retain their host behavior. Set `DEER_FLOW_CONFIG_PATH` before startup. Use a dedicated process without an active extension registry. Calls construct fresh clients and bind the observer only around the host work, including individual stream steps.

Single-turn calls and `--print`, `--cli` and `--json` write a trace on return. Fully consume the stream for an automatic report. Closing early can leave incomplete evidence. The CLI keeps the host's standard output and exit status. An observed PASS does not establish that the host succeeded. Run `kleene doctor run.jsonl --require tools` for actual coverage. The optional `--tui` mode registers the observer only in its own worker process and writes live traces. Diagnose them after each turn.

The embedded host lacks Gateway lead-task notifications. A child execution, context change or prior turn can be unobserved. Do not infer a successful handoff from the parent receipt alone. For full lifecycle observations use the Gateway.

If the final reply carries DeerFlow's model error fallback marker, the Python functions preserve the answer and report `EMBEDDED_FALLBACK`. A stream closed before its terminal event, or a nonzero command exit, marks available evidence `EMBEDDED_INCOMPLETE` and skips the automatic report. A proven discrepancy still takes priority. The adapter never infers failure by matching answer text.

## Reading a team report

Use `kleene doctor run.jsonl --require children --require handoff` to check real coverage. A report can show that a worker completed, its internal tool calls passed, and its returned result failed. Investigate the first conflicting execution and the parent call ID. The verifier never infers ownership from a matching name, value or arrival time.

For ordinary `task` calls, the task store associates a worker with its parent. An explicitly observed dispatch sequence disambiguates repeated call IDs. Without it, a repeated ID stays inconclusive. An independently observed final text or a complete direct-return batch is checked against the parent envelope. The receipt's own digest is checked separately. Unknown result formats, polling timeouts and unlinked batch items may leave the handoff unverified. The parent response can still be checked against the model interface and optional SDK hook.

DeerFlow v2.2.0 disables recursive delegation in the standard `task` tool. When a host supplies nested task events, Kleene follows explicit parent task IDs within each run and thread. Ambiguous parents cannot establish a handoff. Unowned events never create separate traces. Late completion updates the original lead report.

The final output can be a string or a list of text blocks. Kleene reads each block's string `text` field regardless of its `type` label. Like DeerFlow, it joins nonempty strings with newlines. A block without a string value, an entirely empty response or an incomplete batch leaves the parent text comparison unverified. For a complete direct-return batch, Kleene can still detect a changed tool result by comparing the original content digests.

The report lists input and output for direct children separately from the parent. A parent receipt and per-request counts for the same child are never added together. Inconsistent totals are flagged and the affected value is omitted. Cross-round repeated delegations are advisory. Cancellation, retries, identical requests and out-of-order completion alone do not prove corruption.

## Verification

An older tool output can be replaced with a host-generated preview, and a superseded write can have its content elided. The adapter records optional digests of these specific candidate representations. An exact match without provenance is inconclusive. Changing the preview text or another argument such as the file path still fails. This check tracks the formats of the pinned host. Other formats need explicit transform evidence.

With the model observer active, an identical batch of calls from one model decision does not trigger a multi-round loop warning. Reported tool status is checked where both sides explicitly expose it.

Use the CLI to find the first observed discrepancy, inspect coverage gaps or get the full set of findings. The directory command checks each JSONL file separately. Keep each run in its own file.

```bash
kleene diagnose ./kleene-traces --latest
kleene diagnose ./kleene-traces --lang zh
kleene diff before.jsonl after.jsonl
kleene watch active.jsonl --follow
kleene export after.jsonl --before before.jsonl --preview
kleene verify ./kleene-traces/8e61b3f7a64441ae9fea96f4427f1a0d.jsonl --format json
```

Use the generated file name in place of the example above. The `kleene.v1` records contain content and argument digests, IDs, tool names and observation metadata. Raw prompts and tool output are omitted. Manage file retention separately.

The extension records final usage metadata when present. The report identifies repeated message snapshots and retries, counting overlapping requests once. A missing count stays unknown. Changed behavior and possible waste alone never imply an execution error.

### SDK observation

For an application that constructs its model client, register the matching synchronous or asynchronous Kleene hook as the last HTTPX request hook. The installed middleware binds it to the active physical call. For example, pass a dedicated async client to a compatible OpenAI chat model.

```python
import httpx
from kleene import sdk_request_hook

client = httpx.AsyncClient(event_hooks={
    "request": [sdk_request_hook("openai-chat", asynchronous=True)]
})
```

Close the client when the application shuts down. If DeerFlow constructs the provider internally and no hook is available, keep the default or use `kleene sdk-check run.jsonl body.json --provider openai-chat --request 1` with a local capture. Supported projections are openai-chat, openai-responses, anthropic and gemini. Partial or unsupported histories need additional evidence.

Use `kleene export after.jsonl --before before.jsonl -o case.zip` to write a relabeled replay locally. Keep both sides together. Event structure and counts remain visible. Usage is omitted unless explicitly requested with `--include-usage`. Review the package before sharing.

Each captured request records how many visible tool results had completed by then. Parallel returns can arrive out of order and a reused ID in a later turn consumes a new execution. Declared transforms with a matching source digest can be verified. A known budget truncation or externalization on an older host may lack this digest. In that case the original change is inconclusive, and later delivery is still checked against the visible result. Repeated polling is advisory.

| Verdict | Exit code | Meaning |
| --- | --- | --- |
| PASS | 0 | The observed tool handoffs satisfy the checks for this trace. |
| FAIL | 1 | A violation was proven, even if coverage gaps exist. |
| UNKNOWN | 2 | Evidence is incomplete and no violation was proven. |

## Run boundaries

Each lead execution starts with fresh evidence and counters. Children are written into the same JSONL file with independent local indices. With API 0.2.9, the lifecycle hook stores the execution identity privately. Host versions that also seed a task identity allow the observer to recover it when a start notification is missed. Never infer the identity of a detached compaction from the last active run.

DeerFlow v2.2.0 emits detached compaction events. A single independently observed summary call and matching task-local state can verify an unambiguous text transformation. Missing, duplicate or conflicting evidence yields UNKNOWN. Hosts with task-bound events also support delayed delivery to the original task store.

For `summarization` version 2, Kleene compares the source multiset and retained state with the earlier state, and the declared output with the raw stored summary. A matching rendered prompt alone cannot establish this. Single, unambiguous text input blocks can also be corroborated from the summary call. Redaction, chunked inputs, unrelated state rewrites and repeated summary values can leave an explicit gap. Summary meaning and answer quality are outside this check.

The public task lifecycle alone does not expose the complete pending queue or durable commit receipts. Use [explicit snapshot observations](https://github.com/LingYi-Liang/kleene/blob/main/docs/INTEGRATION.md) in applications that own persistence. A changed run ID alone is not evidence of a recovery error.

For direct middleware use, share a collector across the four observers and pass consistent `run_id` and `thread_id` values in runtime context or runnable configuration. A standalone task ID or thread ID can serve as the only identity. When a thread spans multiple runs, provide separate run IDs. For requests without IDs, use `with collector.run_scope("run-42"):` around the entire execution, including child tasks. Unscoped, unidentified calls share one default run per collector.

Use `collector.verify("run-42")` or `collector.bundle_for("run-42")` for a named run. Pass `thread_id=` to disambiguate reused IDs. Inside a scope, `collector.verify()` selects that execution. Live tasks and explicit scopes own their evidence. The collector retains at most 16 recent completed or unscoped standalone runs. A missing, ambiguous or evicted named run raises `KeyError`. Outside an active scope, `collector.bundle` and `collector.verify()` also raise `KeyError` if no default run exists. These lookups never create a run. Enable traces for longer retention.

## Development

Run the integration suite in a DeerFlow host test environment with Kleene 0.2 and the public API available.

```bash
python -m pytest -v
```
