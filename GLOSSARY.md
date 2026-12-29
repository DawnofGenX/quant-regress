# quant-regress

A zero-GPU paired statistical regression gate that compares baseline and candidate evaluation artifacts and decides whether a model change passes or fails CI.

## Language

**Eval Artifact**:
A file or directory of per-item evaluation records produced by a benchmark run (such as `lm-eval --log_samples`, BFCL v3/v4 `*_score.json`, or generic JSONL) for one model variant.
_Avoid_: Dataset, fixture, dump, log file

**Series Key**:
The canonical identity `(task, filter, metric)` that uniquely pairs one benchmark slice between a baseline and a candidate **Eval Artifact**, along with its display label.
_Avoid_: Composite key, tuple key, metric ID

**Sample Series**:
All per-item scores belonging to a single **Series Key** within one **Eval Artifact**, optionally carrying document, target, and prompt integrity hashes.
_Avoid_: Run result, eval slice, arm

**Gate Policy**:
The complete, self-validating set of tolerances, floors, metric polarity overrides, strictness rules, and statistical settings governing a comparison between **Sample Series**.
_Avoid_: Config blob, threshold kwargs, options dict

**Degradation**:
The signed change from baseline to candidate scaled to the metric's units, where a positive value always means the candidate performed worse regardless of whether higher or lower raw scores are better.
_Avoid_: Drop (when referring to lower-is-better metrics), delta (when unsigned)

**Diff Report**:
The complete outcome of comparing two **Eval Artifacts** under a **Gate Policy**, containing every paired metric comparison, its **Verdict**, and any warnings.
_Avoid_: Summary, JSON payload, output object

**Verdict**:
The binary gate decision (`pass` or `fail`) for a single paired **Sample Series** or an entire **Diff Report**.
_Avoid_: Status, result code, check state
