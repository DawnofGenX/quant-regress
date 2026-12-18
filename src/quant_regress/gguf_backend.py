"""GGUF + CUDA backend for quant-regress powered by C++20/CUDA (_quant_regress_cuda)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable

from .adapter import AdapterError

try:
    from . import _quant_regress_cuda as _native
except ImportError as exc:  # pragma: no cover - surfaced with clear message at runtime
    _native = None
    _NATIVE_IMPORT_ERROR = exc
else:
    _NATIVE_IMPORT_ERROR = None


def _require_native():
    if _native is None:
        raise AdapterError(
            "GGUF/CUDA native extension '_quant_regress_cuda' is not built. "
            "Build cpp/ with CMake first (see cpp/CMakeLists.txt). "
            f"Original error: {_NATIVE_IMPORT_ERROR}"
        )
    return _native


def inspect_gguf(path: str | Path):
    """Inspect a GGUF v2/v3 file header and return its verified tensor quant info."""
    native = _require_native()
    return native.inspect_gguf(str(path))


def compute_kl_cuda(ref_logits, quant_logits):
    """Compute full-vocab KL/JS divergence on CUDA GPU."""
    native = _require_native()
    return native.compute_kl_cuda(ref_logits, quant_logits)


def compute_kl_cpu(ref_logits, quant_logits):
    """Compute full-vocab KL/JS divergence on CPU (float64 reference)."""
    native = _require_native()
    return native.compute_kl_cpu(ref_logits, quant_logits)


class GgufModelAdapter:
    """Duck-typed model adapter for QuantHarness backed by LlamaRunner + CUDA."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        max_new_tokens: int = 32,
        n_ctx: int = 2048,
        n_gpu_layers: int = 999,
    ) -> None:
        native = _require_native()
        self.model_path = str(model_path)
        self.max_new_tokens = max_new_tokens
        self._runner = native.LlamaRunner(self.model_path, n_ctx=n_ctx, n_gpu_layers=n_gpu_layers)
        self.gguf_info = self._runner.gguf_info
        self.measured_dtype: str = self.gguf_info.measured_dtype
        self.vocab_size: int = self._runner.vocab_size
        self.last_logits: dict[str, object] = {}

    def answer(self, prompt: str) -> str:
        out = self._runner.generate(prompt, max_tokens=self.max_new_tokens, capture_logits=True)
        self.last_logits[prompt] = out.prompt_last_logits
        return out.text


def _resolve_gguf_path(model_spec: str, precision: str, gguf_map: dict[str, str] | None) -> Path:
    key = precision.lower().strip()
    if gguf_map:
        for k, v in gguf_map.items():
            if k.lower().strip() == key:
                p = Path(v)
                if not p.is_file():
                    raise AdapterError(f"GGUF file for precision {precision!r} not found: {p}")
                return p

    base = Path(model_spec)
    if base.is_dir():
        exact = base / f"{key}.gguf"
        if exact.is_file():
            return exact
        matches = sorted(
            p for p in base.iterdir()
            if p.is_file() and p.suffix.lower() == ".gguf" and key in p.stem.lower()
        )
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise AdapterError(
                f"Ambiguous GGUF files in {base} for precision {precision!r}: "
                f"{[m.name for m in matches]}. Use --gguf-map to disambiguate."
            )
    raise AdapterError(
        f"Could not resolve GGUF file for precision {precision!r} from --model {model_spec!r}. "
        "Pass a directory containing <precision>.gguf or pass --gguf-map prec=path,..."
    )


def parse_gguf_map(raw: str | None) -> dict[str, str]:
    if not raw:
        return {}
    mapping: dict[str, str] = {}
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise AdapterError(
                f"Invalid --gguf-map entry {item!r}; expected 'precision=path/to/model.gguf'"
            )
        k, v = item.split("=", 1)
        mapping[k.strip().lower()] = v.strip()
    return mapping


def build_gguf_factory(
    model_spec: str,
    *,
    gguf_map: dict[str, str] | None = None,
    max_new_tokens: int = 32,
    n_ctx: int = 2048,
    n_gpu_layers: int = 999,
) -> tuple[Callable[[str], GgufModelAdapter], dict[str, GgufModelAdapter]]:
    """Build a QuantHarness-compatible factory and retain adapters for CUDA KL comparison."""
    built: dict[str, GgufModelAdapter] = {}

    def factory(precision: str) -> GgufModelAdapter:
        path = _resolve_gguf_path(model_spec, precision, gguf_map)
        adapter = GgufModelAdapter(
            path,
            max_new_tokens=max_new_tokens,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
        )
        built[precision.lower().strip()] = adapter
        return adapter

    return factory, built


def compute_gguf_kl_summary(
    baseline: GgufModelAdapter,
    candidate: GgufModelAdapter,
) -> dict[str, float | int]:
    """Compute full-vocab CUDA KL-divergence summary across all shared prompts."""
    shared = [p for p in baseline.last_logits if p in candidate.last_logits]
    if not shared:
        return {
            "n_prompts": 0,
            "mean_forward_kl": 0.0,
            "max_forward_kl": 0.0,
            "mean_reverse_kl": 0.0,
            "mean_js_divergence": 0.0,
            "max_abs_logit_diff": 0.0,
            "top1_agreement": 1.0,
        }

    fkl_vals: list[float] = []
    rkl_vals: list[float] = []
    js_vals: list[float] = []
    max_diff = 0.0
    top1_hits = 0

    for prompt in shared:
        m = compute_kl_cuda(baseline.last_logits[prompt], candidate.last_logits[prompt])
        fkl_vals.append(float(m.forward_kl))
        rkl_vals.append(float(m.reverse_kl))
        js_vals.append(float(m.js_divergence))
        max_diff = max(max_diff, float(m.max_abs_logit_diff))
        top1_hits += int(m.top1_match)

    n = len(shared)
    return {
        "n_prompts": n,
        "mean_forward_kl": sum(fkl_vals) / n,
        "max_forward_kl": max(fkl_vals),
        "mean_reverse_kl": sum(rkl_vals) / n,
        "mean_js_divergence": sum(js_vals) / n,
        "max_abs_logit_diff": max_diff if math.isfinite(max_diff) else 0.0,
        "top1_agreement": top1_hits / n,
    }
