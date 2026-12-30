# quant-regress

[![CI](https://github.com/DawnofGenX/quant-regress/actions/workflows/ci.yml/badge.svg)](https://github.com/DawnofGenX/quant-regress/actions/workflows/ci.yml) [![PyPI](https://img.shields.io/pypi/v/quant-regress)](https://pypi.org/project/quant-regress/) ![python](https://img.shields.io/badge/python-3.10%2B-blue) [![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

Zero-GPU paired statistical regression gate for LLM eval artifacts.

Compare baseline and candidate sample logs from **`lm-eval --log_samples`**, **BFCL v3/v4** (`*_score.json`), or generic JSONL and fail CI when quantization degrades quality beyond your threshold.

> **v2.0.0 pivot:** In-process PyTorch CPU quantization (`quantize_dynamic`) and the custom C++/CUDA `llama.cpp` engine (`cpp/`) were removed in `v2.0.0` so `quant-regress` stays tiny (`numpy` only), runtime-agnostic, and fast in CI. Every quantization format (`FP8`, `AWQ`, `GPTQ`, `torchao`, `llm-compressor`, `GGUF`, `ONNX`, `MLX`) works out of the box via eval artifacts. The legacy v1 codebase remains available on git tag [`v1.4.0`](https://github.com/DawnofGenX/quant-regress/tree/v1.4.0). See [`docs/adr/0001-v2-artifact-gate.md`](docs/adr/0001-v2-artifact-gate.md).

## Why Paired Gating?

Comparing two models using aggregate standard errors (`sqrt(SE_1^2 + SE_2^2)`) treats them as independent samples, even though both models answered the exact same documents. Ignoring per-document correlation inflates noise and hides real regressions.

`quant-regress diff` pairs every item by `(task, filter, doc_id)` (or `id`), verifies document/target hashes, and runs:

- **Vectorized paired percentile bootstrap CIs** (NumPy, memory-bounded chunking — 14,000+ MMLU items in milliseconds).
- **Exact two-sided McNemar's test** on discordant flips (`regressed` vs `recovered`) for binary metrics.
- **Polarity & scale safety** (built-in lower-is-better polarity for `lm-eval` metrics, BFCL v3/v4 buckets, `mcp-chaos` behavioral failure rates, and ORT/VLA precision/error metrics; `[0, 1]` higher-is-better and registered failure-rate metrics report in percentage points `"pts"`, continuous errors report in raw units).
- **Strict hash integrity**: `doc_hash` and `target_hash` mismatches fail immediately with exit `2`; `prompt_hash` drift emits a warning (or exit `2` with `--strict-prompts`).
- **CI-native outputs**: strict `0 / 1 / 2` exit codes, JSON report, JUnit XML, and GitHub Step Summary (`--summary-file auto`).

## Quickstart

### CLI

```bash
pip install quant-regress

# 1. Produce paired sample logs with lm-eval (on any GPU/quantizer/serving stack)
lm_eval --model vllm --model_args pretrained=org/model-fp16 \
  --tasks gsm8k --log_samples --output_path runs/baseline

lm_eval --model vllm --model_args pretrained=org/model-awq \
  --tasks gsm8k --log_samples --output_path runs/candidate

# 2. Gate promotion with quant-regress
quant-regress diff runs/baseline runs/candidate \
  --max-drop 2 \
  --min-baseline 0.5 \
  --report quant-regress-report.json \
  --summary-file auto
```

Try it immediately on the bundled fixtures:

```bash
quant-regress diff examples/lm_eval_baseline examples/lm_eval_candidate_pass
quant-regress diff examples/lm_eval_baseline examples/lm_eval_candidate_fail --max-drop 2
quant-regress diff examples/bfcl_baseline examples/bfcl_candidate_drift --max-drop 2
```

### GitHub Action

Runs on `ubuntu-latest` in seconds with a pure `python:3.12-slim` + `numpy` image:

```yaml
- uses: DawnofGenX/quant-regress@v2
  with:
    baseline: runs/baseline
    candidate: runs/candidate
    max-drop: 2
    min-baseline: 0.5
    require-significance: false
    strict-prompts: false
    output-format: junit
    junit-path: quant-regress-junit.xml
    summary-file: auto
```

For immutable CI pins, reference a commit SHA instead of a moving tag.

## Supported Artifact Formats

1. **`lm-eval --log_samples`** (single `samples_*.jsonl` file or output directory, including nested `<output>/<model_slug>/samples_<task>_<timestamp>.jsonl`):
   - Pairs items by `(task, filter, metric, doc_id)` — properly separating multi-filter tasks like GSM8K's `strict-match` and `flexible-extract`.
   - Validates `doc_hash` and `target_hash` match per item when present on both sides.
   - Tracks `prompt_hash` mismatches (warning by default, exit `2` with `--strict-prompts`).
2. **BFCL v3/v4 `*_score.json`** (single score file or nested `score/<model>/**/*_score.json` directory; supports official failed-only JSONL, full-row JSONL, JSON arrays, and headerless per-item JSONL):
   - Reconstructs paired binary per-item series for `accuracy` plus 4 lower-is-better failure-rate buckets (reported in percentage points `"pts"` with paired bootstrap CIs and exact McNemar p-values): `syntax_schema_break`, `silent_arg_drift`, `abstention_collapse`, and `state_cascade` (plus `other_failure` only when an unrecognized `error_type` appears).
   - See the measured 4-point Weight × KV benchmark report: [`docs/benchmarks/bfcl-v4-qwen3-4b/README.md`](docs/benchmarks/bfcl-v4-qwen3-4b/README.md).
3. **Generic JSONL** (for `promptfoo`, `Inspect AI`, `lighteval`, or custom eval scripts):
   ```json
   {"id": "q1", "task": "math", "metric": "exact_match", "correct": true}
   {"id": "q2", "task": "summ", "metric": "rougeL", "score": 0.74}
   ```
   Accepted fields: required `id` + (`score` or `correct`); optional `task`, `filter`, `metric`, `doc_hash`, `target_hash`, `prompt_hash`.

## CLI Reference (`quant-regress diff`)

| Flag | Default | Purpose |
|---|---|---|
| `baseline` / `candidate` | required | Sample JSONL file or `lm-eval` output directory |
| `--metric` | all shared | Comma-separated metric filter |
| `--filter` | all shared | Comma-separated `lm-eval` filter filter |
| `--max-drop` | `2.0` | Maximum allowed degradation (`pts` for `[0, 1]` higher-is-better, raw delta otherwise) |
| `--min-baseline` | unset | Baseline quality floor (fraction in `[0, 1]` for `pts` metrics) |
| `--higher-is-better` / `--lower-is-better` | built-in table | Override metric polarity |
| `--require-significance` | `false` | PASS degradations above `--max-drop` whose paired bootstrap CI includes zero |
| `--strict-granularity` | `false` | Exit `2` when `--max-drop` is finer than `100/n` for binary `pts` metrics |
| `--strict-prompts` | `false` | Exit `2` on `prompt_hash` mismatches instead of warning |
| `--allow-partial` | `false` | Intersect shared item IDs instead of exiting `2` when ID sets differ |
| `--resamples` / `--alpha` / `--seed` | `10000` / `0.05` / `0` | Bootstrap configuration |
| `--output-format` | `text` | Stdout format: `text`, `json`, or `junit` |
| `--report` | unset | Write full JSON report to path |
| `--junit-path` | alongside `--report` | Write JUnit XML to path |
| `--summary-file` | unset | Append Markdown table (`auto` uses `$GITHUB_STEP_SUMMARY`) |
| `--dry-run` | `false` | Validate policy, files, pairing, and hashes without running bootstrap/McNemar |

### Exit Codes

- `0` — PASS (within tolerance, or `--dry-run` validation succeeded)
- `1` — FAIL (degradation exceeded `--max-drop`, or baseline breached `--min-baseline`)
- `2` — Usage / configuration / malformed artifact / broken pairing / hash mismatch

## Precision & Reliability Eval Suite

`quant-regress` is the statistical CI gate at the center of a four-repo suite — every producer emits paired JSONL/score artifacts directly consumable by `quant-regress diff` with zero extra flags in `v2.1.0+`:

| Repository | Layer | Headline Result |
|---|---|---|
| **[`quant-regress`](https://github.com/DawnofGenX/quant-regress)** (`PyPI 2.1.0`) | Zero-GPU paired CI gate + BFCL v3/v4 adapter | `Qwen3-4B` Weight×KV: `15/0` one-way abstention collapse on `irrelevance` (`p=0.0078`, `p=0.0156`) |
| **[`mcp-chaos`](https://github.com/DawnofGenX/mcp-chaos)** (`PyPI 0.1.0`) | Wire-level JSON-RPC fault-injection proxy + Inspect AI plugin | `Qwen3-4B` Colab T4: `95% → 65%` pass (`p=0.03125`), `5/5` injection leaks incl. unauthorized `$5,000` transfer |
| **[`quant-regress-ort`](https://github.com/DawnofGenX/quant-regress-ort)** (C++20) | ONNX Runtime `v1.32.0` CPU/CUDA precision backend | `2.67×` CPU QDQ INT8 ResNet-18 speedup vs. CUDA `Memcpy` fallback; 7-DoF action metrics |
| **[`libero-vla-quant-suite`](https://github.com/DawnofGenX/libero-vla-quant-suite)** (Docker/OSMesa) | Observation-aligned LIBERO quantized-VLA precision suite | `SmolVLA` RTX 5090 Laptop 24 GB: `BF16` `100%` → `INT8` `48%` (`4%` grip flip) → `NF4` `2%` within `ε=0.05` |

## License

MIT — see [`LICENSE`](LICENSE).
