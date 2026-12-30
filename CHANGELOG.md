# Changelog

All notable changes to quant-regress. This project follows semantic versioning.

## 2.1.0

### Added

- **Native polarity & rate scaling for companion evaluation suites** (`quant_regress.gate`):
  - Added `mcp-chaos` behavioral failure buckets (`duplicate_side_effect`,
    `hallucinated_recovery`, `injection_compliance`, `unbounded_retry_or_abort`)
    and `gripper_flip` to `LOWER_IS_BETTER_RATE_METRICS` (auto lower-is-better,
    reported in percentage points `"pts"` when values fall in `[0, 1]`).
  - Added continuous error & latency metrics from `quant-regress-ort` and
    `libero-vla-quant-suite` (`action_l1_error`, `action_l2_error`,
    `action_linf_error`, `xyz_pos_mae`, `rot_mae`, `kl_divergence`,
    `js_divergence`, `logit_l2_error`, `episode_steps`, `step_latency_ms`) to
    `LOWER_IS_BETTER_METRICS` (auto lower-is-better, raw units).
- **`README.md`** — added unified 4-repo Precision & Reliability Suite table.

## 2.0.0

### Breaking — Zero-GPU artifact regression gate pivot

- **Removed v1 in-process inference backends** (`adapter.py`, `evalset.py`,
  `harness.py`, `gguf_backend.py`, `lm_eval_baseline.py`, `cpp/`, `evals/`,
  `results/`, `scripts/`, and `torch`/`transformers` dependencies). The v1
  codebase remains permanently preserved on git tag `v1.4.0`. See
  [`docs/adr/0001-v2-artifact-gate.md`](docs/adr/0001-v2-artifact-gate.md).
- **Replaced CLI with `quant-regress diff BASELINE CANDIDATE`** targeting
  paired sample logs instead of loading models inside CI.
- **Updated GitHub Action (`action.yml` / `quant_regress.action` / `Dockerfile`)**
  to a pure `python:3.12-slim` + `numpy` image with no shell `entrypoint.sh`,
  backed by a single shared option table (`quant_regress.options`). Inputs:
  `baseline`, `candidate`, `max-drop`, `min-baseline`, `metric`, `filter`,
  `higher-is-better`, `lower-is-better`, `require-significance`,
  `strict-granularity`, `strict-prompts`, `allow-partial`, `output-format`,
  `report-path`, `junit-path`, and `summary-file`.

### Added

- **`GLOSSARY.md`** — canonical domain language (`Eval Artifact`,
  `Series Key`, `Sample Series`, `Gate Policy`, `Degradation`, `Diff Report`,
  `Verdict`).
- **`quant_regress.bfcl`** — pure-stdlib BFCL v3/v4 `*_score.json` loader
  supporting official failed-only JSONL, full-row JSONL, JSON arrays, and
  headerless per-item JSONL, decomposing failures into 4 lower-is-better
  percentage-point buckets (`syntax_schema_break`, `silent_arg_drift`,
  `abstention_collapse`, `state_cascade`, plus `other_failure` for unrecognized
  error types).
- **`quant_regress.loaders`** — streaming line-by-line ingestion for
  `lm-eval --log_samples` (single files and nested
  `<output>/<model>/samples_*.jsonl` directories, multi-filter separation,
  ambiguous-task detection), BFCL v3/v4 `*_score.json`, and generic paired JSONL
  (`id` + `score`/`correct`), unified behind `SeriesKey` and a shared accumulator.
- **`quant_regress.stats`** — chunked vectorized NumPy paired percentile
  bootstrap CIs (`paired_bootstrap_ci`) and overflow-safe exact two-sided
  McNemar's test (`mcnemar_exact_pvalue`).
- **`quant_regress.gate`** — immutable, upfront-validated `GatePolicy`
  (failing fast pre-I/O including under `--dry-run`), staged `diff_series`
  (align/hash → measure/test → verdict), hard `doc_hash`/`target_hash`
  integrity checks, `prompt_hash` drift warnings (`--strict-prompts`), built-in
  polarity and unit/scale safety (percentage points for `[0, 1]`
  higher-is-better metrics, raw delta otherwise), baseline floors, granularity
  checks, and `regressed_ids`/`recovered_ids`.
- **`quant_regress.render`** — pure rendering module for JSON (alpha-honest
  `ci` + `confidence_level`), text, Markdown, and JUnit XML (`ci_<pct>_<label>`).
- **`quant_regress.options` & `quant_regress.action`** — single option table
  and pure-Python Docker/GitHub Action entrypoint invoking `cli.main`
  in-process.
- **Bundled `examples/` fixtures** (`lm_eval_baseline`,
  `lm_eval_candidate_pass`, `lm_eval_candidate_fail`) and self-test Docker
  smoke checks for exit codes `0`, `1`, and `2`.

## 1.4.0

### Added — GGUF + CUDA backend with a full-vocab KL gate

- **`--backend gguf`** — a C++20/CUDA engine (`cpp/`, built against `llama.cpp`)
  that scores quantized GGUF checkpoints on GPU, with a pybind11 module for the
  Python CLI and a standalone `quant-regress-gguf` binary. The default `hf`
  backend is unchanged.
- **`--gguf-map precision=path,...`** — explicit precision → GGUF file mapping;
  the existing `--precisions`/`--baseline-precision` names are resolved against
  it (`f16`, `q8_0`, `q6_k`, `q4_k_m`, `q3_k_s`, `q2_k`, ...).
- **`measured_dtype`** — reads the GGUF v2/v3 binary tensor table in C++ and
  records the actual `ggml_type` distribution instead of trusting filenames;
  a `q4_k_m` file on Qwen2.5-0.5B turned out to be
  `Q5_0(132)+F32(121)+Q8_0(13)+Q4_K(12)+Q6_K(12)`.
- **Full-vocab CUDA KL divergence** — `kl_divergence.cu` computes forward KL,
  reverse KL, Jensen–Shannon divergence and top-1 agreement over the whole
  vocabulary (3-pass, float64-accumulated). `--max-kl` turns the mean forward
  KL into a failure gate; the report gets a `CUDA Full-Vocab KL Divergence vs
  baseline` table.
- **Committed measurements** — `results/gguf_classify_ladder.json` and
  `results/gguf_arith_ladder.json` (Qwen2.5-0.5B-Instruct, RTX 5090 Laptop,
  CUDA 12.8) and [`docs/gguf_cuda_backend.md`](docs/gguf_cuda_backend.md).
  Notable: `q2_k` still scores 78.3% with `--scorer contains` while its
  `mean_fwd_kl` is 2.45 and top-1 agreement is 3.3% — the case for `--max-kl`.
  Building the extension (`cmake -B build -G Ninja && cmake --build build`) is
  required before `--backend gguf` works; the pure-Python install is unaffected.

### Added — an independent lm-eval perplexity baseline, and a retracted claim

- **`quant_regress.lm_eval_baseline`** + `scripts/regen_lm_eval_baseline.py` —
  measures `Qwen/Qwen2.5-0.5B-Instruct` on `wikitext` (5 documents, lm-eval
  0.4.13): fp32 word perplexity **17.0159** vs dynamic INT8 **243.4676**
  (+226.4517 points against a 2.0-point kill threshold). Committed under
  `results/lm_eval_fp32.json` / `results/lm_eval_int8.json` and written up in
  [`docs/lm_eval_baseline.md`](docs/lm_eval_baseline.md).
- **The earlier claim is retracted.** README used to say token-level proxies
  such as perplexity/KL "routinely report that a quantized model is fine";
  on this checkpoint and path the proxy *does* detect the collapse. The repo
  now says task accuracy is necessary because it measures the capability you
  care about, and whether a token-level proxy notices is empirical — not a
  slogan.
- `evaluate_delta()` encodes the kill rule and `tests/test_lm_eval_baseline.py`
  guards both the committed artifacts and the verdict direction.

### Docs

- CI / PyPI / Python / license badges in the README.

### Action surface

Unchanged: `action.yml` inputs and defaults, exit codes and the `hf` backend are
identical to 1.3.0. The GGUF engine is CLI-only and opt-in, so `@v1` consumers
see no behavioural change.

## 1.3.0

### Added — the drop now carries an error bar

The headline number was a point estimate. `+30.0 pts` on 60 cases is two wrong
answers out of sixty, and "one case flipped" and "the quantized model cannot do
the task" printed identically. A gate whose whole pitch is *no quiet lies about
numbers* cannot omit the interval.

- **`quant_regress.stats.paired_bootstrap_drop_ci`** — paired percentile
  bootstrap over case identity (10 000 resamples, alpha 0.05, seeded, stdlib
  only). Paired because both arms answer the *same* cases: resampling the two
  arms independently would measure variance the comparison does not have.
- **Every report carries the interval.** The text report prints
  `95% CI of the drop (int8): 18.3 to 43.3 points (n=60, 10000 resamples)`, the
  markdown table gains a `95% CI (pts)` column, JUnit gains a
  `drop_ci_95_<precision>` property, and `results/*.json` gains `drop_ci_95` and
  `drop_significant` per candidate plus a top-level `statistics` block.
- **`--require-significance`** (Action input `require-significance`) — a drop
  whose interval contains zero is reported as PASS with an explicit note
  instead of as a regression. The default is unchanged: the gate still fails on
  the point estimate, because silently ignoring a real regression is worse than
  flagging a noisy one. Use the flag when a one-case delta should not block a
  merge.
- **`--summary-file`** (Action input `summary-file`, default `auto`) — appends
  the markdown report to `$GITHUB_STEP_SUMMARY`. It appends rather than
  overwrites so successive runs accumulate, and a write failure warns on stderr
  without ever changing the exit code.

### Changed — what the measured cases now say about the tolerance

The committed 60-case runs give intervals 12-25 points wide (arithmetic int8
drop 18.3 to 43.3 points, sentiment int8 drop 88.3 to 100.0) while the Action's
default tolerance is 2 points. That is not a bug in the interval; it is the
gate being honest that a 60-case set cannot resolve a 2-point effect. Read
`--max-drop-points` as a policy threshold on the point estimate and the interval
as the resolution you actually have.

Report shape changed (markdown column, JUnit properties); exit codes and every
existing flag are unchanged.

## 1.2.0

### Changed — the eval scenario is no longer a single 20-case arithmetic stub

The published measurement used to be 20 one-step word problems with
`--max-drop-points 2.0`. At 20 cases one case is worth 5.00 points, so a
2-point tolerance was unreachable: the gate silently enforced "zero new
errors", and nothing told the user their threshold was finer than the set could
express. Both eval sets are now 60 cases (1.67 points per case), the harness
computes granularity, and the CLI says so.

- **`evals/sets/arith-tiered.jsonl`** — 60 arithmetic word problems, 20 each at
  `easy` (one step), `medium` (three addends or a division step) and `hard`
  (distractor clause), spread across add/sub/mul/div.
- **`evals/sets/classify.jsonl`** — 60 sentiment cases (30 positive / 30
  negative) with **declared answer aliases** (`pos`, `positive`, `Positive.`),
  so a task whose label vocabulary is closed is scored exactly instead of by
  numeral extraction.
- **`Case` gained `accept`, `category` and `difficulty`.** `accept` is a
  validated list of extra accepted answers; an alias equal to `expected` is
  dropped, and a bad value raises `EvalSetError` naming the line. Both extra
  fields are carried into every report, so a regression can be read per task
  family and per difficulty tier instead of as one aggregate number.
- **`ComparisonResult` reports `points_per_case`, `tolerance_reachable`,
  `granularity_warning`, `regressed`/`recovered` case ids and per-category
  tallies.** `--strict-granularity` turns the warning into exit 2 *before any
  model is loaded*.
- **The markdown and JUnit reports name the cases.** Markdown gains a
  per-category table and a "Regressed cases" list; JUnit gains one
  `<testcase classname="quant_regress.int8" name="int8/arith-e03">` per case,
  so a red build points at a case rather than at a percentage.

### Fixed — `fp32` was not fp32

`transformers` loads a checkpoint in the dtype named by its config;
`Qwen/Qwen2.5-0.5B-Instruct` declares `bfloat16`. The `fp32` backend was
`return model`, so the arm labelled fp32 ran bf16 weights, and
`quantize_dynamic` then raised `expected scalar type Float but found BFloat16`
on exactly those checkpoints. `--precision fp32` now casts with `model.float()`,
int8 casts before quantizing, and every arm records the dtype it actually
measured (`torch.float32`, `torch.bfloat16`, `torch.qint8`) in the report — the
baseline included, because the mislabel was possible precisely because only
candidates carried it.

### Fixed — the measuring tool could manufacture a false green

`regen_real_model.py` scored every set with the numeral scorer. On the
sentiment set that produced 0/60 at *both* precisions: a perfectly flat
comparison, and the gate printed `PASS`. `--scorer auto` (new default) uses the
numeral scorer only when every expected answer is a numeral and the harness
default (exact match + declared aliases) otherwise, and records the choice in
the artifact. `--max-new-tokens` now defaults to 32 instead of 8, because 8
truncated every word problem that reasons before answering — the old figures
measured truncation.

### Added — the Action can reach the response cache

`--response-cache` existed in the CLI but `action.yml` and the entrypoint
whitelist did not know it, so the feature was unreachable from the Action.
`response-cache` is now an input, passed through only when non-empty.

### Added — the published measurement covers both task families

`scripts/regen_real_model.py` regenerates `results/real_model_arith.json` and
`results/real_model_classify.json`, prints per-category and per-difficulty
tables, and in its no-argument fast path prints every committed artifact, so all
numbers the README quotes come from one command. `--set`, `--precisions`,
`--out`, `--min-accuracy`, `--max-cases`, `--max-new-tokens` and `--scorer` make
a different checkpoint or a smoke run a one-liner.

## 1.1.0

### Added — the prompt is rendered the way the model expects to read it

- **Chat models are prompted through their own chat template.** Llama-3,
  Mistral-Instruct and every other instruction-tuned checkpoint carry a
  template in the tokenizer, and that is how `--system-prompt` reaches them.
  Before this, the system prompt and the user turn were pasted as
  `f"{system_prompt}\n{prompt}"`, which is input the model was never trained
  on: it answers with conversational filler instead of the expected token,
  so the accuracy being measured is the accuracy of a *broken prompt* —
  and the marginal-decision damage this tool exists to detect is invisible.
  `--system-prompt` now goes through `apply_chat_template` when the
  tokenizer actually carries a template.
- **`--version`** prints the installed version. Handy for pinning a ref in a
  workflow or filing a bug; previously the only way to read it was to import
  the package.
- **`--dry-run`** validates the configuration and exits **without loading a
  model**. A typo'd precision, a self-comparison
  (`--baseline-precision int8 --precisions int8`), a NaN drop threshold, a
  percentage where a fraction belongs, or a missing eval set is now caught in
  milliseconds instead of after a multi-GB download. Exit 0 = usable, 2 = not.
  Every check a dry run performs is the same check the real run performs
  first, so a config that passes a dry run is never rejected later.

### Fixed — a base model's tokenizer is not a chat model

- `apply_chat_template` is defined on **every** transformers tokenizer,
  including base models like BERT and GPT-2 that have no template at all —
  calling it there raises
  `ValueError: Cannot use chat template functions because tokenizer.chat_template
  is not set`. The template is only used when the tokenizer *carries* one
  (`chat_template` is a set string), so non-chat architectures keep the
  original concatenation path and are not turned into exit 2. This was caught
  by the new real-model integration test, not by the fakes — a fake only has
  an attribute if the test gives it one.

### Tests — 109 → 135, and every new test proven load-bearing

- **A real checkpoint runs through the whole pipeline.** No test before this
  proved that `EvalSet.load` → `build_model_factory` → `QuantHarness.compare`
  → `to_dict` compose on real weights, which is exactly where the silent-PASS
  defects lived. Uses `hf-internal-testing/tiny-random-bert`; the accuracy of
  a randomly-initialised checkpoint is meaningless, so the tests assert the
  pipeline's *contract* (whole set scored per precision, the accounting
  invariant `correct + misclassified == total`, and that the int8 arm really
  was quantized) rather than a score that would make CI a coin flip.
- **Every CLI flag is proven to reach its destination.**
  `--max-new-tokens`, `--cache-dir`, `--hf-token`, `$HF_TOKEN` fallback, and a
  non-default `--baseline-precision` were all parsed and then silently dropped
  by `main()`: the flag is accepted, the run succeeds, and the value never
  influences the measurement. Each now has a forwarding test, each verified
  load-bearing by deleting the forwarding and watching that test go red.
- **The `labels=` path in `_predict` is covered.** A logits-only model with no
  `id2label` is a real model shape and its label-mapping branch had no test at
  all — the id2label branch was covered, this one was not.
- **`misclassified` contents are asserted**, including that the JSON report
  carries them, so a red build names the cases that got worse.
- **`adapter.SUPPORTED` and `harness.SUPPORTED_PRECISIONS` cannot drift** —
  two literals describing the same set, with the CLI validating against one
  and the adapter against the other.
- **The exit-code contract (0/1/2) is asserted directly**, as are
  `normalise()` on non-string input, a row of JSON scalars loading instead of
  crashing, and `_count_quantized` reading 0 on an fp32 model (the number the
  quantize guard's whole threshold rests on).

## 1.0.3 — pinned at `v1`

### Fixed — the measurement path could OOM, crash, or certify a fake quantization

- **Models are released as soon as their measurement finishes**, in a `finally` so
  a raising scorer cannot leak one. Two precisions means two models, and a 7B
  checkpoint held twice is ~28 GB on a runner with far less.
- **The fp32 original is dropped and a collection forced** right after
  `quantize_dynamic` returns, so peak memory is no longer 2x the model size.
- **A broken model exits 2 instead of tracebacking.** `_predict` failures are
  re-raised as `RegressError` (a `RuntimeError`), which the CLI already catches. An
  unhandled `TypeError` from a broken model previously exited **1** — the code
  meaning "accuracy regressed", i.e. a broken model impersonating a regression.
- **An unwritable `--report` path exits 2 with a message** instead of crashing
  after the measurement already produced a verdict.
- **The quantize guard fires on the swap count alone.** It previously required
  `and blocked:`, a second condition a small `nn.Linear` model can never satisfy —
  so an encoder with a handful of Linear layers passed with an "int8" arm that was
  fp32 in all but name, and the gate compared a model against itself.
- **The incomplete-run check now works.** `_measure` recorded `total=len(eval_set)`
  — the *declared* size — so the check in `compare()` compared a number against
  itself and could never fire. It records the count actually scored, so a set that
  yields fewer cases than it declares is refused rather than reported as a verdict.

### Added — the CLI surface

- `--scorer exact|contains`. A fixed pair, not an expression: this tool runs on
  arbitrary PRs, and evaluating one would be code execution.
- `--labels`, `--system-prompt`, `--hf-token` (falls back to `$HF_TOKEN`).
- `--output-format text|json|junit` with `--junit-path`. JUnit is what Jenkins,
  GitLab and the GitHub test-results pane read.
- `--progress-every N`, printed to **stderr** so stdout stays parseable.
- **Precisions are validated before any model is built**, so a typo like `int4`
  costs nothing to discover instead of a full download.
- **`to_dict()` carries `misclassified` ids for every arm** — a red build names the
  cases that got worse.

### Added — the Action

- The entrypoint binds **named** arguments (`--eval <path> …`) instead of
  `$1..$7` positionally. The positional list silently mis-bound the moment a flag
  was added: `--max-new-tokens` could arrive as `--min-accuracy`.
- New inputs: `baseline-precision`, `max-new-tokens`, `scorer`, `system-prompt`,
  `labels`, `output-format`, `junit-path`, `hf-token`. All default to the previous
  behaviour.

### Fixed in the test suite

- `test_action_contract.py` pins the action's argument translation, including that
  an empty `--min-accuracy` is dropped rather than forwarded as `""` (which would
  fail validation and disable the floor).
- Coverage added for four paths that were reachable but unguarded: the
  incomplete-run refusal, the empty-eval-set refusal, a custom scorer actually
  being called, and default-scorer normalisation. The first of those exposed the
  real `total=len(eval_set)` defect above.
- Every new guard was verified load-bearing by re-introducing the bug and
  confirming the specific test goes red, then green on restore.

## 1.0.2 — pinned at `v1`

### Fixed

- **A baseline equal to a candidate was silently accepted**, so the harness compared
  a model against itself, produced a 0.0-point drop, and reported PASS having measured
  no quantization at all. Now refused before any model loads.
- **The logits path ignored the prompt.** It passed `input_ids=[[1]]` regardless of
  the question, so every case got the same prediction and the comparison was
  meaningless; a tokenizer-less logits model was scored on that dummy input. The
  prompt is tokenized now, and such a model is refused with an actionable error.
- **A non-UTF-8 eval set crashed with `UnicodeDecodeError`** (exit `1` — the code
  meaning "accuracy regressed", so a bad file impersonated a real regression), and a
  JSON row that was not an object surfaced as a bare `KeyError`. Both raise
  `EvalSetError` naming the line and showing a valid example row.
- **The `v1.0.1` release failed to publish**: its tag pointed at a commit whose
  `pyproject.toml` still declared `0.1.1`, so PyPI rejected the duplicate wheel with
  `400 File already exists`. The tag has been re-cut at the version bump, and a
  release test now fails if a version tag ever points at a commit carrying a different
  version.

### Fixed in the test suite

- `test_logits_only_model_uses_labels_not_a_stringified_logit` exercised the dummy
  input the fix removes, so it could not fail on the bug it guards. It now supplies a
  tokenizer and keeps its real assertion — that `id2label` yields `"no"` rather than the
  stringified logit `"0.9"`. Every guard added here was verified load-bearing by
  re-introducing the bug and confirming the run goes red, then green on restore.

## Unreleased — pinned at `v1` as of 2026-10-07

The `v1` tag was moved from `53402e8` to `05b0135` so that the ref the README tells
users to pin carries the fixes below. **If you pinned `@v1` before this date, you were
running code with every one of these defects and need to re-sync your lockstep.**

### Fixed — the gate could PASS a real regression

- **The "int8" arm could be fp32 in the transformer body.** `quantize_dynamic` only
  replaces module types in torch's own mapping table, which covers `nn.Linear`.
  Architectures whose blocks use something else — GPT-2 and GPT-J use
  `transformers.Conv1D` — were left entirely unquantized apart from one out-of-block
  `lm_head`. Measured on `tiny-random-gpt2`: 20 `Conv1D` modules untouched, exactly
  1 module quantized. The tool then reported `drop_points: 0.0`, `verdict: pass`, for
  a model it never quantized. Now refused with an actionable message and exit `2`.
- **The prompt was scored as the model's answer.** `generate()` returns the input ids
  followed by the new ones, and the harness decoded the whole tensor, so the prediction
  began with the question asked. Under exact-match scoring the generate path was
  unsatisfiable: every case scored 0 at every precision, the drop was 0.00 points, and
  the gate reported PASS. Only the continuation is decoded now.
- **Non-finite and negative thresholds inverted or disabled the gate.** `nan` and
  `+inf` made every comparison false, so PASS always won; a negative threshold made the
  test "the quantized model must be at least as bad", so a collapse would pass and a
  healthy model would fail. Both are rejected. `0` is deliberately still allowed.
- **`--precisions ""` reported PASS having compared nothing.** With no candidates,
  `worst_drop_points` fell back to `default=0.0`. Now refused before any model loads.
- **`--eval` pointing at a directory exited `1`.** A directory passes `exists()`, then
  `read_text()` raised an uncaught `IsADirectoryError`, which surfaced as the exit code
  meaning "accuracy regressed" — a config mistake impersonating a real regression.
  Now exit `2`. This also fixes named pipes and devices, on which `read_text()` blocks
  forever.

### Added

- **`--min-accuracy`** — gate the baseline's own quality, as a fraction (`0.5`, not
  `50`). Without it a model that is wrong at every precision produces a 0.00-point
  drop and passes, so a green build was not evidence the model works. A floor breach is
  a *quality* failure (exit `1`), not a configuration error (exit `2`): the tool
  measured correctly and the answer is no. Opt-in; behaviour and exit codes are
  unchanged when it is not passed. Also exposed as an Action input.
- `results/int8_collapse.json` is committed, so the README's headline table is auditable
  without running anything.
- `scripts/regen_quiet_model.py` + `results/quiet_model.json` regenerate the
  "change is not quality" figures.

### Known limitations

- Only `fp32` and dynamic `int8` are supported. AWQ/GPTQ/GGUF/NF4 are out of scope.
- `AutoModelForCausalLM` only. Cross-encoders, classifiers and embedders cannot be
  loaded through the CLI — including the cross-encoder that motivated this tool.
- CPU only. No batching, no progress output, no `--scorer` flag on the CLI.
- The bundled `evals/fixtures/collapse.jsonl` is driven by a stub model and proves the
  gate fires on a controlled collapse; it is not evidence about any real checkpoint.

## 0.1.1 — 2026-10-04

- Fixed the documented `pip install` path; verified a clean-venv install.
- `fix(self-test)`: pin the exit-code contract instead of asserting a real model
  regresses.

## 0.1.0 — 2026-10-03

- First release: Action + CLI + library, exit codes 0/1/2, Trusted Publishing.