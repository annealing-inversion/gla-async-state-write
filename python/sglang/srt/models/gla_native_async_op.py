# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0
"""Native GLA async state-write op loader.

The per-token CUDA stream/event bookkeeping lives in the C++ extension. Python
only decides whether the FLA recurrent decode call is eligible for the
experimental path.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


def _layer_enabled(layers: str, layer_idx: int | None) -> bool:
    layers = (layers or "none").strip().lower()
    if layers in {"", "none", "baseline", "false", "0"}:
        return False
    if layers == "all":
        return True
    if layer_idx is None:
        return False
    return int(layer_idx) in {
        int(item.strip()) for item in layers.split(",") if item.strip()
    }


def gla_native_async_enabled(layer_idx: int | None) -> bool:
    return (
        os.getenv("SGLANG_GLA_ASYNC_STATE_WRITE", "0") == "1"
        and _layer_enabled(
            os.getenv("SGLANG_GLA_ASYNC_STATE_WRITE_LAYERS", "all"),
            layer_idx,
        )
    )


@lru_cache(maxsize=1)
def _load_native_module():
    this_dir = Path(__file__).resolve().parent
    sources = [
        str(this_dir / "gla_native_async_state_write.cpp"),
        str(this_dir / "gla_native_async_state_write_kernel.cu"),
    ]
    return load(
        name="sglang_gla_native_async_state_write",
        sources=sources,
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        verbose=os.getenv("SGLANG_GLA_NATIVE_ASYNC_BUILD_VERBOSE", "0") == "1",
    )


def fused_recurrent_gla_async_state_write_decode(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gk: torch.Tensor,
    initial_state: torch.Tensor,
    scale: float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if scale is None:
        scale = k.shape[-1] ** -0.5
    return _load_native_module().async_state_write_decode(
        q,
        k,
        v,
        gk,
        initial_state,
        float(scale),
    )
