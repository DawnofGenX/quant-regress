# GGUF + CUDA Backend (`--backend gguf`)

Measured on `Qwen/Qwen2.5-0.5B-Instruct` quantized with `llama-quantize` and evaluated on an NVIDIA GeForce RTX 5090 Laptop GPU (`sm_120`, CUDA 12.8).

## Sentiment (`evals/sets/classify.jsonl`, 60 cases, `--scorer contains`)

Committed artifact: [`results/gguf_classify_ladder.json`](../results/gguf_classify_ladder.json)

| precision | accuracy | drop vs f16 | mean_fwd_kl | top1_agree | measured_dtype |
|---|---|---|---|---|---|
| `f16` | 55.0% (33/60) | — | — | — | `gguf:F16(169)+F32(121)` |
| `q8_0` | 51.7% (31/60) | +3.3 pts | 0.015259 | 96.7% | `gguf:Q8_0(169)+F32(121)` |
| `q6_k` | 55.0% (33/60) | +0.0 pts | 0.029703 | 90.0% | `gguf:Q8_0(145)+F32(121)+Q6_K(24)` |
| `q4_k_m` | 60.0% (36/60) | -5.0 pts | 0.608762 | 63.3% | `gguf:Q5_0(132)+F32(121)+Q8_0(13)+Q4_K(12)+Q6_K(12)` |
| `q3_k_s` | 18.3% (11/60) | +36.7 pts (FAIL) | 3.513535 | 0.0% | `gguf:Q4_0(144)+F32(121)+Q3_K(24)+Q8_0(1)` |
| `q2_k` | 78.3% (47/60) | -23.3 pts | 2.453441 | 3.3% | `gguf:F32(121)+Q4_0(120)+Q3_K(24)+Q5_0(24)+Q8_0(1)` |

Notice two things:
1. `q2_k` scores 78.3% under `--scorer contains` despite `mean_fwd_kl = 2.453441` and `3.3%` top-1 agreement — demonstrating why `--max-kl` catches distribution drift that substring matching hides.
2. `measured_dtype` reads the GGUF v3 tensor table directly: `q4_k_m` on this 0.5B architecture actually fell back to `Q5_0(132)+Q8_0(13)+Q4_K(12)+Q6_K(12)` rather than uniform `Q4_K`.

## Arithmetic (`evals/sets/arith-tiered.jsonl`, 60 cases, `--scorer contains`)

Committed artifact: [`results/gguf_arith_ladder.json`](../results/gguf_arith_ladder.json)

| precision | accuracy | drop vs f16 | mean_fwd_kl | top1_agree |
|---|---|---|---|---|
| `f16` | 30.0% (18/60) | — | — | — |
| `q8_0` | 28.3% (17/60) | +1.7 pts | 0.005411 | 96.7% |
| `q6_k` | 31.7% (19/60) | -1.7 pts | 0.016649 | 95.0% |
| `q4_k_m` | 31.7% (19/60) | -1.7 pts | 0.059186 | 93.3% |
| `q3_k_s` | 33.3% (20/60) | -3.3 pts | 0.453798 | 88.3% |
| `q2_k` | 41.7% (25/60) | -11.7 pts | 0.296448 | 78.3% |
