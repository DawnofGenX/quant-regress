# AGENTS.md

## Overview
`quant-regress` (`v2.1.0`) is a zero-GPU, pure-Python + NumPy paired statistical regression gate for LLM, MCP-agent, ONNX Runtime, and VLA eval artifacts. It compares paired baseline and candidate sample logs (`lm-eval --log_samples`, BFCL v3/v4 `*_score.json`, or generic JSONL from `mcp-chaos`, `quant-regress-ort`, and `libero-vla-quant-suite`) and enforces a strict CI exit-code contract (`0` pass, `1` regression or baseline floor failure, `2` usage/policy/pairing/schema error).

Domain terminology lives in [`GLOSSARY.md`](GLOSSARY.md). The legacy v1 in-process PyTorch (`quantize_dynamic`) and C++/CUDA GGUF (`cpp/`) backends were removed for v2.0.0 and remain preserved on git tag `v1.4.0`. See [`docs/adr/0001-v2-artifact-gate.md`](docs/adr/0001-v2-artifact-gate.md).

## Architecture / Module Map
- `src/quant_regress/stats.py` — Vectorized chunked NumPy paired percentile bootstrap CIs (`paired_bootstrap_ci`), `is_binary_array`, and overflow-safe log-space exact two-sided McNemar test (`mcnemar_exact_pvalue`).
- `src/quant_regress/bfcl.py` — Pure-stdlib BFCL v3/v4 `*_score.json` parser (failed-only JSONL, full-row JSONL, JSON arrays, and headerless per-item JSONL) and deterministic 4-bucket failure classifier (`syntax_schema_break`, `silent_arg_drift`, `abstention_collapse`, `state_cascade`, plus `other_failure` when needed).
- `src/quant_regress/loaders.py` — Streaming artifact loader (`load_artifact`, `SeriesKey`, `SampleSeries`, `SampleItem`, `LoaderError`) feeding `lm_eval`, `bfcl`, and `generic` adapters into one shared `_SeriesAccumulator`.
- `src/quant_regress/gate.py` — Upfront self-validating `GatePolicy`, polarity/scale resolution, staged `diff_series` (align/hash → measure/test → verdict), and `diff_artifacts`.
- `src/quant_regress/render.py` — Pure report rendering module owning all four output adapters (`render_text`, `render_json` / `report_to_dict`, `render_markdown`, `render_junit` / `build_junit_tree`), unit-aware formatting, alpha-honest CI labels, and ID-preview truncation.
- `src/quant_regress/options.py` — Single shared option table (`DIFF_OPTIONS`, `ACTION_OPTION_SPECS`) backing both the CLI and the GitHub Action entrypoint, plus `parse_action_bool` and `policy_from_namespace`.
- `src/quant_regress/cli.py` — `quant-regress diff BASELINE CANDIDATE` CLI dispatching to `gate.py` and `render.py`, writing optional report/JUnit/step-summary files, and returning `0`/`1`/`2`.
- `src/quant_regress/action.py` — Pure-Python Docker / GitHub Action entrypoint (`python -m quant_regress.action`) translating `--flag value` inputs via `options.py` and invoking `cli.main` in-process (no `entrypoint.sh`).
- `examples/` — Bundled `lm-eval` (`lm_eval_baseline`, `lm_eval_candidate_pass`, `lm_eval_candidate_fail`) and BFCL v3 (`bfcl_baseline`, `bfcl_candidate_drift`) fixtures for smoke tests.
- `tests/` — Pytest suite covering stats, loaders, BFCL 4-bucket parsing, gate, render, CLI, in-process Action contract, and release-tag integrity.

## Commands
```bash
# Run tests
.venv/bin/python -m pytest -v

# CLI smoke checks
.venv/bin/python -m quant_regress.cli --version
.venv/bin/python -m quant_regress.cli diff examples/lm_eval_baseline examples/lm_eval_candidate_pass
.venv/bin/python -m quant_regress.cli diff examples/lm_eval_baseline examples/lm_eval_candidate_fail --max-drop 2

# Action entrypoint smoke check
.venv/bin/python -m quant_regress.action --baseline examples/lm_eval_baseline --candidate examples/lm_eval_candidate_pass
```

## Conventions & Pitfalls
- **Runtime dependencies stay minimal:** `numpy>=1.24` only. Do not pull `torch`, `transformers`, shell scripts, or native builds back into core.
- **Python `bool` is a subclass of `int`:** Always check `isinstance(x, bool)` explicitly before `isinstance(x, (int, float))` in loaders and policy validators.
- **Signed degradation convention:** Positive `degradation` always means the candidate got worse relative to the baseline (for both higher-is-better and lower-is-better metrics).
- **Alpha-honest CI naming:** JSON uses `"ci"` plus `"confidence_level"` / `"alpha"` in `"statistics"`; JUnit uses `ci_{pct}_{label}`. Never hardcode `ci_95`.
- **Upfront policy validation:** `GatePolicy` validates all artifact-independent invariants (`max_drop`, `min_baseline`, polarity overrides, `resamples`, `alpha`, `seed`) before disk I/O — including under `--dry-run`.
- **Action contract:** `tests/test_action_contract.py` enforces 1:1 parity between `action.yml`, `options.ACTION_OPTION_SPECS`, and `quant_regress.action.main` in-process. `action.py` checks `Path.exists()` (files or directories).
- **Release tags:** `tests/test_release_tags.py` verifies `pyproject.toml` and `src/quant_regress/__init__.py` versions match and that every `vX.Y.Z` tag points at its matching commit.
