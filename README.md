# deerflow-extension-kleene

Standalone DeerFlow extension integrating [Kleene](https://github.com/LingYi-Liang/kleene) — a three-valued (`PASS` / `FAIL` / `UNKNOWN`) runtime verifier for AI agent tool calls and context consistency.

## Design

- Uses **only** the public `deerflow-extension-api>=0.2.16,<0.3` contract (`Placement.TOOL_RAW`, `TOOL_VISIBLE`, `MODEL_LOGICAL`, `MODEL_PHYSICAL`, and `ContextCompactionObserver`).
- Zero private `deerflow.*` imports and zero mutations to requests or messages.
- Strict three-valued safety: until compaction-aware verification and subagent isolation are implemented, observing context compaction or `AgentScope.SUBAGENT` records an explicit `CoverageGap` so Kleene returns **`UNKNOWN`** rather than a misleading `PASS` (while proven violations still surface as **`FAIL`**).

## Configuration

Enable the extension in DeerFlow and optionally set `trace_path` to emit digest-only `kleene.v1` JSONL traces:

```yaml
extensions:
  - use: deerflow_extension_kleene:install
    config:
      enabled: true
      trace_path: ./kleene-trace.jsonl
      allow_legacy_dangling_marker: true
```

Verify recorded traces offline with the standalone CLI:

```bash
kleene verify ./kleene-trace.jsonl
```

## Development

Run the integration test suite in a DeerFlow host test environment (`deerflow-extension-api>=0.2.16`):

```bash
python -m pytest tests -q
```
