# ai-search

AI-powered search and replace CLI for codebases, running fully with a local LLM (via Ollama).

`ai-search` is built for natural-language refactoring requests like:

```text
find all occurrences of "foo(...)"
that perform write operations
and replace with "foo(..., ctx)"
in all rust files
```

It combines:
- `ripgrep` for fast candidate search
- a local model (Ollama) for intent + semantic decisions
- `git`-style diff preview before file writes

## Why this project

Traditional search/replace is fast but blind to intent. LLMs understand intent but can be unsafe when directly mutating files.

This tool uses a structured, staged pipeline:
1. interpret instruction (structured JSON)
2. search candidates with `rg`
3. ask model for per-match decisions
4. show diff/matches
5. apply only with explicit confirmation

## Core capabilities

- Natural language search/replace requests
- Local model only (no cloud dependency required)
- `plan`, `preview`, `apply`, and `run` workflows
- Colorized diff output and match highlighting
- Search-only mode (`--search-only`) for discovery workflows
- Debug mode (`--debug`) that prints raw model request/response per stage

## Architecture (high level)

- `src/cli.rs`
  - command handling and orchestration
  - progress reporting, summaries, and apply confirmation
- `src/ollama.rs`
  - LLM calls for instruction interpretation and per-file decision batches
  - strict JSON contract parsing
- `src/search.rs`
  - `rg --json` integration and candidate extraction
- `src/planner.rs`
  - confidence filtering, overlap checks, materialized edit planning
- `src/diff.rs`
  - git-style/fallback diff generation + stats
- `src/ui.rs`
  - colorized UX, progress bars, debug sections
- `src/types.rs`
  - plan/candidate/decision/edit data contracts

## Requirements

- Rust toolchain
- `ripgrep` (`rg`)
- `git`
- Ollama running locally

Example Ollama setup:

```bash
ollama serve
ollama pull qwen2.5-coder:7b
```

## Install / Build

```bash
cargo build --release
./target/release/ai-search --help
```

## Quick start

### 1) One-shot flow (`run`)

```bash
ai-search run "find all rust files with \"pooling\" and replace with \"pooling(ctx)\"" --model qwen2.5-coder:7b
```

`run` = `plan + preview + apply prompt`.

### 2) Search-only discovery

```bash
ai-search run "search all markdown files and highlight \"pooling\"" --search-only --model qwen2.5-coder:7b
```

### 3) Staged flow (`plan` -> `preview` -> `apply`)

```bash
ai-search plan "find all occurrences of \"foo(...)\" and replace with \"foo(..., ctx)\"" --model qwen2.5-coder:7b
ai-search preview --plan-file target/ai-search/plan-YYYYMMDD-HHMMSS.json
ai-search apply --plan-file target/ai-search/plan-YYYYMMDD-HHMMSS.json
```

## Demo video

<video src="assets/demo/ai-search-demo-2026-02-07.mov" controls playsinline width="100%"></video>

If your Markdown viewer does not render embedded video, use the direct file link:
[assets/demo/ai-search-demo-2026-02-07.mov](assets/demo/ai-search-demo-2026-02-07.mov)

## Debug mode

Use `--debug` to inspect model interactions:

```bash
ai-search --debug run "search all markdown files and highlight \"pooling\"" --model qwen2.5-coder:7b
```

Debug output includes:
- `llm.interpret.request`
- `llm.interpret.response`
- `llm.decide.request.<file>`
- `llm.decide.response.<file>`

This is the fastest way to diagnose model misunderstandings.

## Safety model

- Interpretation is model-driven and schema-based.
- Apply is explicit (interactive confirmation unless `--yes`).
- Overlapping/conflicting edits are rejected.
- If no applicable edits are produced, tool shows matched locations.

## Practical tips

- Prefer stronger coding models (7B+ recommended) for stable intent following.
- Keep prompts explicit:
  - include target scope (`in all rust files`)
  - clearly say replace intent (`replace with ...`) or search-only
- Use `--ext` / `--glob` when you need hard constraints.

## Running tests

```bash
cargo test
```
