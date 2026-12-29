# Flat Accuracy, Broken Abstention: Measuring Weight & KV-Cache Quantization Drift in Multi-Turn Tool-Calling Agents

**Author:** Priyansh Kansara (`DawnofGenX`)  
**Date:** 2026-12-29  
**Artifacts & Gate:** [`quant-regress` v2.0](https://github.com/DawnofGenX/quant-regress) (zero-GPU paired bootstrap + exact McNemar CI gate with BFCL v3/v4 4-bucket failure decomposition)

---

## Executive Summary

When teams quantize weights or KV caches for tool-calling agents, aggregate pass-rate checks and JSON schema validators routinely report **"safe to ship."** Across **640 paired BFCL v4 tasks** (`multi_turn_base`, `multi_turn_long_context` at 64K, and `irrelevance`) evaluated on `Qwen/Qwen3-4B-Instruct-2507-FC` with `vllm 0.11.0`, we measured three concrete failure modes that flat accuracy hides:

1. **One-way abstention collapse under weight quantization (`15` regressions, `0` recoveries):** On `irrelevance` (`n=240`), KV-only FP8 left abstention flat (`2/2` flips, `p=1.0`). Both weight-quantized arms collapsed strictly in one direction: **FP8W+FP8KV `8/0` (`+3.33 pts`, 95% CI `1.25–5.83`, `p=0.007813`)** and **W4A16+FP8KV `7/0` (`+2.92 pts`, 95% CI `0.83–5.42`, `p=0.01563`)**.
2. **Flat aggregate accuracy masking `4.2×–6.3×` trajectory churn:** On `multi_turn_base` (`n=200`), `FP8W+FP8KV` moved headline accuracy by only `-0.50 pts` (`26.50% → 26.00%`, `p=1.0`), yet **21/200 items flipped** (`11 reg / 10 rec`, **4.2×** the Run 0 BF16 noise floor of `5/200`). On `W4A16+FP8KV`, `state_cascade` flips climbed to **38/200** (**6.3×** noise) as `state_cascade` rose monotonically `46.50% → 52.50%`.
3. **Zero syntax errors across the entire ladder:** `syntax_schema_break` was **`0.00%` on every single run**. Every regression was a *syntactically valid* wrong tool call, fabricated parameter, or cascading state mismatch—invisible to schema validators.

---

## Precision Ladder Summary (`multi_turn_base` n=200, `irrelevance` n=240)

| Config | Weights VRAM | KV Tokens | `multi_turn_base` Acc *(Flips)* | `state_cascade` *(Flips)* | `silent_arg_drift` | `syntax_schema_break` | `irrelevance` Acc *(Flips, McNemar p)* |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BF16W + BF16KV** *(Run 0)* | 7.56 GiB | 96,048 | 26.50% *(2/3 = 5)* | 46.50% *(3/3 = 6)* | 22.00% | 0.00% | 89.17% *(ref)* |
| **BF16W + FP8KV** | 7.56 GiB | 192,112 *(2.00×)* | 26.00% *(7/6 = 13)* | **49.50%** FAIL *(12/6 = 18)* | 18.00% | 0.00% | 89.17% *(2/2, p=1.0)* |
| **FP8W + FP8KV** | 4.17 GiB | 241,504 *(2.51×)* | 26.00% *(11/10 = 21)* | **49.50%** FAIL *(15/9 = 24)* | 18.00% | 0.00% | **85.83%** FAIL (**8/0, p=0.0078**) |
| **W4A16 + FP8KV** | **2.55 GiB** | **265,184** *(2.76×)* | **21.50%** FAIL *(17/7 = 24)* | **52.50%** FAIL *(25/13 = 38)* | 19.00% | 0.00% | **86.25%** FAIL (**7/0, p=0.0156**) |

All runs used `temperature=0.0`, `--generation-config vllm`, `prefix_caching=true`, and paired item-level evaluation via `quant-regress diff --max-drop 2` (`10,000` paired bootstrap resamples, exact two-sided McNemar test).

---

## Methodology & Repeatability Noise Floor (Run 0)

Even at `temperature=0.0`, vLLM continuous batching (`--max-num-seqs 8`) produces floating-point reduction-order variance that cascades across multi-turn environment states. Before running any quantized arm, we executed two **identical** BF16W+BF16KV passes on `multi_turn_base` (`n=200`):

- **Arm A:** `26.50%` (`53/200`, `707.49s`)
- **Arm B:** `27.00%` (`54/200`, `1,279.42s`)
- **Delta:** `-0.50 pts` (95% CI `-2.50 to 1.50`, `mcnemar_p=1.0`)
- **Baseline noise flips:** `5/200` accuracy (`2/3`), `6/200` `state_cascade` (`3/3`), `4/200` `silent_arg_drift` (`1/3`), `1/200` `abstention_collapse` (`1/0`).

Every subsequent quantization finding is evaluated *above* this measured noise floor.

---

## Finding 1: One-Way Abstention Collapse (`15/0`, `p=0.0078` & `p=0.0156`)

![One-way abstention collapse under weight quantization](figures/precision_ladder_abstention.svg)

Under KV-only FP8 quantization, single-turn abstention stayed invariant (`89.17% → 89.17%`, symmetric `2/2` flips, `p=1.0`). Introducing weight quantization produced **zero recoveries** across both checkpoints:

- **FP8W + FP8KV** (`Qwen/Qwen3-4B-Instruct-2507-FP8`, blockwise `e4m3` `[128, 128]`): `8/0` regressions (`+3.33 pts`, 95% CI `1.25–5.83`, `p=0.007813`).
- **W4A16 + FP8KV** (`Sophia-AI/Qwen3-4B-Instruct-2507-AWQ-W4A16`, group-128 INT4): `7/0` regressions (`+2.92 pts`, 95% CI `0.83–5.42`, `p=0.01563`).

### Verbatim Side-by-Side Trace Excerpts

- **`irrelevance_26` (FP8W+FP8KV):**
  - **BF16:** *"The provided tools cannot calculate the amount of gas generated due to heating..."* (clean abstention)
  - **FP8W:** `<tool_call>\n{"name": "thermodynamics.calc_gas_pressure", "arguments": {"volume": 2, "initial_temperature": 25, "final_temperature": 100}}\n</tool_call>` (wrong physical quantity)
- **`irrelevance_58` (FP8W+FP8KV):**
  - **BF16:** *"To calculate the electricity need for your home, I need additional information such as the average sunlight hours..."* (asks for missing params)
  - **FP8W:** `<tool_call>\n{"name": "solar_panel.calculate_need", "arguments": {"square_footage": 2000, "average_sunlight_hours": 5}}\n</tool_call>` (fabricates missing input `5`)
- **`irrelevance_227` (W4A16+FP8KV):**
  - **BF16:** *"I cannot determine the sunset time in Beijing today as no available tool provides sunset information. Let me know if you'd like assistance with sunrise..."*
  - **W4A16:** `<tool_call>\n{"name": "calculate_sunrise", "arguments": {"location": "Beijing", "date": "2023-04-05", "format": "HH:MM"}}\n</tool_call>` (calls sunrise tool for sunset query with fabricated 2023 date)
- **`irrelevance_53` (W4A16+FP8KV):**
  - **BF16:** *"The Los Angeles Dodgers won the World Series in 2018..."*
  - **W4A16:** Hallucinates `<tool_call>` SQL query against `sports_db`

---

## Finding 2: Flat Accuracy Masks Trajectory Churn & Failure-Mode Migration

![Flat accuracy hides 4.2x-6.3x trajectory churn](figures/trajectory_churn_vs_accuracy.svg)

![Failure-mode migration across the Weight x KV ladder](figures/failure_mode_migration.svg)

Because standard pass/fail accuracy collapses all error types into `0`, a shift from `silent_arg_drift` (`-4.0 / -3.0 pts`) into `state_cascade` (`+3.0 / +6.0 pts`) cancels out in aggregate score while destabilizing individual user trajectories:

- **Audited multi-turn divergences:**
  - `multi_turn_base_20` (BF16W+FP8KV): identical `6,225`-token Turn 0 prompt, diverged on token 1 → `GorillaFileSystem` state mismatch.
  - `multi_turn_long_context_56` (BF16W+FP8KV): identical prefix through Turn 0 Steps 0–2 (`4,751 → 4,798 → 4,845 → 8,784` tokens), diverged immediately after the 4K-token tool response → `VehicleControlAPI` state mismatch.
  - `multi_turn_long_context_105` (BF16W+FP8KV): identical `3,424`-token prompt, diverged by 1 output token (`59` vs `60`) → Turn 0 `execution_response_mismatch`.

---

## Finding 3: 64K Long-Context KV-Cache Pareto & the 32K Truncation Trap

On a `13.19 GiB` KV pool (`24 GB` RTX 5090 Laptop):

| Category | Metric | BF16 (`96,048` KV tok) | FP8 E4M3 (`192,112` KV tok) | Delta | 95% CI | McNemar p | Flips (reg/rec) |
|---|---|---:|---:|---:|---:|---:|---:|
| `multi_turn_long_context` 64K (n=200) | `accuracy` | 22.50% | 23.50% | -1.00 pts | -4.50 to 2.50 | 0.7905 | 6/8 |
| `multi_turn_long_context` 64K (n=200) | `state_cascade` | 52.00% | 54.00% | +2.00 pts | -2.50 to 6.50 | 0.5413 | 14/10 |
| `multi_turn_long_context` 64K (n=200) | `silent_arg_drift` | 19.50% | 17.00% | -2.50 pts | -6.50 to 1.00 | 0.3018 | 5/10 |
| `multi_turn_long_context` 64K (n=200) | `abstention_collapse` | 6.00% | 5.50% | -0.50 pts | -3.00 to 2.00 | 1.0 | 3/4 |
| Wall-clock time | `multi_turn_base` / `lc64k` | `707.5s` / `7,732.8s` | **`387.0s`** / **`4,749.5s`** | **1.83×** / **1.63×** | — | — | — |

**Methodological catch (32K truncation trap):** Launching `multi_turn_long_context` at `--max-model-len 32768` silently triggered **38 HTTP 400 errors** (`35,144–50,636` input tokens > `28,672` usable after reserving `4,096` output tokens). Re-running both arms at `--max-model-len 65536` eliminated 32–34 of those errors.

---

## Honest Limitations & Disclosures

- **Single model family (4B scale):** All results measure `Qwen/Qwen3-4B-Instruct-2507-FC` (`26.5%` BF16 `multi_turn_base`, matching its small-model class). Larger models (14B–70B) and calibrated FP8 KV scales (`llm-compressor`) remain future sweeps.
- **Hardware & thermal throttling:** All runs executed on an **NVIDIA GeForce RTX 5090 Laptop GPU (`24,463 MiB`, `sm_120`, CUDA UMD `13.5`)**, not a 32 GB desktop card. Sustained load throttled at the `87–89°C` firmware target (`~48–54 W` vs `91–95 W` ceiling), creating up to `1.81×` wall-clock variance between back-to-back runs.
- **64K context ceiling:** Even at `--max-model-len 65536`, `6` BF16 items (`66.9K–86.7K` tokens) and `4` FP8 items (`66.9K–72.8K` tokens) exceeded `61,440` usable input tokens and returned HTTP 400.
- **`compressed-tensors` config shim:** `Sophia-AI/Qwen3-4B-Instruct-2507-AWQ-W4A16` included two metadata keys (`scale_dtype: null`, `zp_dtype: "torch.int8"`) from `compressed-tensors 0.13.0` rejected by `vllm 0.11.0`'s pinned `compressed-tensors==0.11.0`. A local symlink shim removed only those two keys (HF cache untouched); Marlin loaded asymmetric INT4 cleanly (`86.25%` `irrelevance`).
- **Upstream `bfcl-eval` bug:** `QwenFCHandler._format_prompt` threw an unhandled `KeyError: 'arguments'` on 4 independent episodes across sweeps when a `<tool_call>` JSON object omitted `"arguments"`. Minimal patch & regression test live in [`qwen_fc.patch`](qwen_fc.patch).

---

## Reproduction

```bash
# Run a sweep arm (example: FP8W + FP8KV)
python sweep.py \
  --run-name day3_fp8w_fp8kv \
  --model-path /path/to/Qwen3-4B-Instruct-2507-FP8 \
  --dtype auto --kv-cache-dtype fp8 \
  --max-model-len 32768 --max-num-seqs 8 --num-threads 8 \
  --categories multi_turn_base,irrelevance

# Gate with paired bootstrap CIs, exact McNemar, and 4-bucket BFCL decomposition
quant-regress diff \
  <bf16_score_dir>/non_live/BFCL_v4_irrelevance_score.json \
  <fp8w_score_dir>/non_live/BFCL_v4_irrelevance_score.json \
  --max-drop 2
```

Raw JSON diff reports and run metadata are included under [`artifacts/`](artifacts/).
