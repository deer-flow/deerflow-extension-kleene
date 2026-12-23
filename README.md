# deerflow-extension-kleene

[Kleene](https://github.com/LingYi-Liang/kleene) checks whether a tool result reaches the model with the right call ID, name, arguments and declared transformations. The extension observes `TOOL_RAW`, `TOOL_VISIBLE`, `MODEL_LOGICAL` and `MODEL_PHYSICAL` through the public `deerflow-extension-api>=0.2.16,<0.3` contract. It leaves requests and messages untouched.

## Configuration

Add the entry to `plugins` in DeerFlow's `config.yaml`.

```yaml
plugins:
  - use: deerflow_extension_kleene:install
    config:
      enabled: true
      trace_path: ./kleene-traces/
      allow_legacy_dangling_marker: false
```

- `enabled` defaults to true. Both boolean settings accept true/false, yes/no, on/off and 1/0, including case-insensitive strings. Invalid values raise a configuration error.
- Omit `trace_path` to keep evidence in memory. A directory receives one `<uuid>.jsonl` per observed execution. A new path ending in `.jsonl` is used as written for the first execution. If the file already exists, including after a restart, the extension creates a sibling such as `trace-<uuid>.jsonl`. Other new paths are directories.
- By default, only a `MIDDLEWARE_INJECTION` provenance stamp identifies a synthetic placeholder. DeerFlow `18113de7` also produces unstamped dangling-tool messages. Set `allow_legacy_dangling_marker: true` only if you need to recognize those legacy English error prefixes. A real tool error can have the same prefix.

## Verification

Run the CLI on **one file at a time**. Kleene 0.1 pairs evidence by sequence within a single bundle. Concatenating traces can produce false findings.

```bash
kleene verify ./kleene-traces/8e61b3f7a64441ae9fea96f4427f1a0d.jsonl
```

Use the generated file name in place of the example above. The `kleene.v1` records contain content and argument digests, IDs, tool names and observation metadata. Raw prompts and tool output are omitted. Manage file retention separately.

| Verdict | Exit code | Meaning |
| --- | --- | --- |
| PASS | 0 | Coverage is complete and the observed bindings are consistent. |
| FAIL | 1 | A violation was proven, even if coverage gaps exist. |
| UNKNOWN | 2 | Evidence is incomplete and no violation was proven. |

## Run boundaries

Each lead execution starts with fresh evidence and counters. The middleware reads the host task store from the runtime. Compaction marks only the affected execution with `COMPACTION_UNSUPPORTED`, including a late notification delivered on its original store. A detached manual compaction has no run to mark. Subagent execution adds `SUBAGENT_UNSUPPORTED` to the parent. The extension does not collect child tool results into the lead bundle.

For direct middleware use, share a collector across the four observers and pass consistent `run_id` and `thread_id` values in runtime context or runnable configuration. A standalone task ID or thread ID can serve as the only identity. When a thread spans multiple runs, provide separate run IDs. For requests without IDs, use `with collector.run_scope("run-42"):` around the entire execution, including child tasks. Unscoped, unidentified calls share one default run per collector.

Use `collector.verify("run-42")` or `collector.bundle_for("run-42")` for a named run. Pass `thread_id=` to disambiguate reused IDs. Inside a scope, `collector.verify()` selects that execution. Live tasks and explicit scopes own their evidence. The collector retains at most 16 recent completed or unscoped standalone runs. A missing, ambiguous or evicted named run raises `KeyError`. Enable traces for longer retention.

## Development

Run the integration suite in a DeerFlow host test environment with Kleene 0.1 and the public API available.

```bash
python -m pytest -v
```
