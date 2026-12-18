"""Unit and differential CUDA/CPU tests for the C++20/CUDA GGUF backend."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

native = pytest.importorskip("quant_regress._quant_regress_cuda")
from quant_regress.cli import main as cli_main
from quant_regress.gguf_backend import (
    compute_kl_cpu,
    compute_kl_cuda,
    inspect_gguf,
    parse_gguf_map,
)


def _write_synthetic_gguf_v3(path: Path, arch: str, file_type: int, tensor_types: list[int]) -> None:
    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", 3)  # version
    buf += struct.pack("<Q", len(tensor_types))  # tensor_count
    buf += struct.pack("<Q", 2)  # kv_count

    # KV 1: general.architecture (STRING = 8)
    buf += pack_str("general.architecture")
    buf += struct.pack("<I", 8)
    buf += pack_str(arch)

    # KV 2: general.file_type (UINT32 = 4)
    buf += pack_str("general.file_type")
    buf += struct.pack("<I", 4)
    buf += struct.pack("<I", file_type)

    # Tensor infos
    for idx, ttype in enumerate(tensor_types):
        buf += pack_str(f"blk.{idx}.weight")
        buf += struct.pack("<I", 2)  # n_dims
        buf += struct.pack("<QQ", 64, 64)
        buf += struct.pack("<I", ttype)
        buf += struct.pack("<Q", idx * 4096)

    path.write_bytes(bytes(buf))


def test_cuda_kl_identical_is_zero():
    rng = np.random.default_rng(0)
    logits = rng.standard_normal(4096).astype(np.float32)
    m = compute_kl_cuda(logits, logits)
    assert m.forward_kl == pytest.approx(0.0, abs=1e-12)
    assert m.reverse_kl == pytest.approx(0.0, abs=1e-12)
    assert m.js_divergence == pytest.approx(0.0, abs=1e-12)
    assert m.max_abs_logit_diff == pytest.approx(0.0, abs=1e-12)
    assert m.top1_match == 1


def test_cuda_kl_matches_cpu_float64_at_qwen_vocab_scale():
    rng = np.random.default_rng(42)
    vocab = 151_936
    ref = (rng.standard_normal(vocab) * 4.0).astype(np.float32)
    quant = ref + rng.normal(0.0, 0.25, vocab).astype(np.float32)

    g = compute_kl_cuda(ref, quant)
    c = compute_kl_cpu(ref, quant)

    assert g.forward_kl == pytest.approx(c.forward_kl, rel=1e-10, abs=1e-12)
    assert g.reverse_kl == pytest.approx(c.reverse_kl, rel=1e-10, abs=1e-12)
    assert g.js_divergence == pytest.approx(c.js_divergence, rel=1e-10, abs=1e-12)
    assert g.max_abs_logit_diff == pytest.approx(c.max_abs_logit_diff, rel=1e-6, abs=1e-6)
    assert g.top1_match == c.top1_match


def test_cuda_kl_extreme_logits_no_nan():
    ref = np.array([1000.0, 999.0, -1000.0, 0.0], dtype=np.float32)
    quant = np.array([998.0, 1000.0, -999.0, 1.0], dtype=np.float32)
    g = compute_kl_cuda(ref, quant)
    c = compute_kl_cpu(ref, quant)
    assert np.isfinite(g.forward_kl)
    assert np.isfinite(g.js_divergence)
    assert g.top1_match == 0
    assert g.forward_kl == pytest.approx(c.forward_kl, rel=1e-10, abs=1e-12)


def test_inspect_gguf_v3_header_and_tensor_types(tmp_path: Path):
    p = tmp_path / "fake-q4km.gguf"
    # 12=Q4_K, 14=Q6_K, 0=F32
    _write_synthetic_gguf_v3(p, "qwen2", 15, [12, 12, 14, 0])
    info = inspect_gguf(p)
    assert info.version == 3
    assert info.architecture == "qwen2"
    assert info.file_type == 15
    assert info.tensor_count == 4
    assert dict(info.tensor_types) == {"Q4_K": 2, "Q6_K": 1, "F32": 1}
    assert "Q4_K(2)" in info.measured_dtype
    assert "Q6_K(1)" in info.measured_dtype


def test_inspect_gguf_rejects_bad_magic(tmp_path: Path):
    p = tmp_path / "bad.gguf"
    p.write_bytes(b"NOPE" + b"\x00" * 64)
    with pytest.raises(RuntimeError, match="Invalid GGUF magic"):
        native.inspect_gguf(str(p))


def test_cli_gguf_dry_run_accepts_quant_names():
    rc = cli_main([
        "--backend", "gguf",
        "--eval", "evals/sets/classify.jsonl",
        "--baseline-precision", "f16",
        "--precisions", "q8_0,q4_k_m,q3_k_s,q2_k",
        "--dry-run",
    ])
    assert rc == 0


def test_parse_gguf_map():
    m = parse_gguf_map("F16=/tmp/a.gguf, q4_k_m = /tmp/b.gguf")
    assert m == {"f16": "/tmp/a.gguf", "q4_k_m": "/tmp/b.gguf"}
