# ADR 0001: Pivot `quant-regress` v2.0.0 to a Zero-GPU Artifact Regression Gate

- **Status:** Accepted
- **Date:** 2026-12-28
- **Tag preserving v1:** `v1.4.0`

## Context

`quant-regress` v1.x bundled model loading, quantization, and inference inside the CI gate:

1. The default PyTorch CPU backend relied on `torch.ao.quantization.quantize_dynamic`, which PyTorch has deprecated in favor of `torchao` and which few production LLM teams deploy.
2. The opt-in GGUF/CUDA backend (`cpp/`) required a local `llama.cpp` build and hardcoded `CMAKE_CUDA_ARCHITECTURES 120` (RTX 5090), could not ship in the PyPI wheel or Docker Action, bypassed chat-template rendering via `.answer()`, held all candidate models resident in VRAM for post-hoc KL, and captured only `prompt_last_logits`.
3. Meanwhile, `lm-evaluation-harness` (`lm-eval`) leaves a real CI-gating gap: its default comparison helper uses an unpaired two-sample z-test over aggregate standard errors rather than paired per-document tests over `--log_samples` outputs.

## Decision

For `v2.0.0`, delete the in-process `hf` and `cpp/`/`gguf` backends from `main` (preserved permanently on git tag `v1.4.0`) and make `quant-regress` a **zero-GPU, pure-Python + NumPy paired statistical regression gate**:

- Primary command: `quant-regress diff BASELINE CANDIDATE`
- Inputs: `lm-eval --log_samples` files/directories (including multi-filter tasks and nested `<output>/<model>/samples_*.jsonl` layouts) and generic paired JSONL (`id` + `score`/`correct`).
- Verification: strict item-ID alignment, hard `doc_hash`/`target_hash` integrity checks, and `prompt_hash` drift warnings (or exit `2` with `--strict-prompts`).
- Statistics: chunked vectorized NumPy paired percentile bootstrap CIs (fast on 14k+ item benchmarks like MMLU) and exact two-sided McNemar p-values on binary discordant flips.
- CI contract: pure `python:3.12-slim` + `numpy` Docker Action, JUnit XML, JSON report, GitHub Step Summary, and strict `0 / 1 / 2` exit codes.

## Rejected Alternatives

- **Maintaining `quantize_dynamic` and `cpp/` alongside `diff`:** Keeps multi-GB PyTorch/CUDA dependencies and `llama.cpp` ABI churn inside a tool whose actual value is statistical CI gating.
- **Shipping an OpenAI-compatible HTTP runner (`--baseline-url` / `--candidate-url`) in v2.0:** Re-introduces provider quirks and cannot compute honest full-vocab KL divergence over truncated `top_logprobs` (e.g., vLLM caps `top_logprobs` at 20). Deferred unless real user demand justifies it.
- **Building a GGUF quant-ladder / imatrix optimizer:** Competes directly with `llama-perplexity --kl-divergence`, `llama-imatrix`, and community dynamic-quant tools.

## Consequences

- `pip install quant-regress` and the GitHub Action depend only on `numpy>=1.24` and run in seconds on `ubuntu-latest`.
- Every quantization format (`FP8`, `AWQ`, `GPTQ`, `torchao`, `llm-compressor`, `GGUF`, `ONNX`, `MLX`) is supported out of the box via sample logs.
- Users who still want the v1 PyTorch CPU or C++/CUDA GGUF runner should pin git tag `v1.4.0`.
