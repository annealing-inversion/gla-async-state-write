# GLA Async State Write Prototype

This repository contains a research prototype for accelerating GLA decode in the
SGLang native path by splitting recurrent state write-back from the main
attention output computation.

The prototype targets the GLA decode recurrence:

```text
S_t = S_{t-1} * decay_t + k_t v_t
output_t = q_t * S_t
```

The async path preserves the exact decode semantics while changing the schedule:

```text
main stream:
  output_t = sum_K(q_t * decay_t * S_{t-1}) + dot(q_t, k_t) * v_t
  # does not materialize or write S_t

side stream:
  S_t = S_{t-1} * decay_t + k_t v_t
  # writes a new state buffer, not in-place over S_{t-1}
```

Before the same layer reads recurrent state again, the main stream waits on the
side stream completion event and switches to the new state tensor.

## Scope

This is not a standalone model package. It is an experimental overlay for an
SGLang checkout close to:

```text
SGLang commit: 5a15cde858ea09b77116212a39356f2fc51b8584
Model used in experiments: gla-1.3B-100B
Runtime dtype: bfloat16
Tensor parallel size: 1
```

The repository intentionally includes only the prototype code needed for the
native GLA path:

- `python/sglang/srt/models/gla.py`
- `python/sglang/srt/models/gla_native_async_op.py`
- `python/sglang/srt/models/gla_native_async_state_write.cpp`
- `python/sglang/srt/models/gla_native_async_state_write_kernel.cu`
- `python/fla/layers/gla.py`
- `python/fla/__init__.py`
- `python/fla/layers/__init__.py`

Model weights, Nsight profiles, benchmark raw logs, and private stage reports are
not included.

## Runtime Switches

The async path is disabled by default.

```bash
export SGLANG_GLA_ASYNC_STATE_WRITE=1
export SGLANG_GLA_ASYNC_STATE_WRITE_LAYERS=all
```

Optional diagnostics:

```bash
export SGLANG_GLA_STATE_WRITE_TIMING=1
```

Baseline:

```bash
export SGLANG_GLA_ASYNC_STATE_WRITE=0
```

## Example Launch

Do not use the Transformers fallback. The experiment is intended for the SGLang
native GLA path.

```bash
export PYTHONPATH=/path/to/gla-async-state-write/python:/path/to/sglang/python:$PYTHONPATH

python3 -m sglang.launch_server \
  --model-path /models/gla-1.3B-100B \
  --trust-remote-code \
  --dtype bfloat16 \
  --tp-size 1 \
  --max-running-requests 1 \
  --max-total-tokens 4096 \
  --disable-cuda-graph \
  --disable-piecewise-cuda-graph
```

Recommended request settings for the small decode benchmark:

```text
max_tokens = 64
temperature = 0
```

## Results Summary

The final native-op prototype avoids the earlier Python-level recurrent hook and
keeps the existing fused projection, gate, output projection, cache, and MLP
path. After optimizing `gla_output_only_kernel`, the main output-only kernel
dropped from roughly `64.5 us` to about `5.5-6.8 us` in the measured setup.

Five-run SGLang native end-to-end benchmark summary:

```text
baseline mean: 53.75 tok/s
async mean:    61.52 tok/s
mean speedup:  +14.52%
```

These numbers were measured with CUDA graph disabled, one running request, and
the GLA 1.3B checkpoint outside this repository.

## Prior Attempts

Earlier prototypes explored similar scheduling ideas on mixed-attention and
wrapper-level paths. Those versions were useful for validating the math but did
not accelerate end-to-end decode because they bypassed the native fused
SGLang/FLA path and introduced extra per-token Python scheduling, small GEMV/GEMM
kernels, and event overhead. Those failed experimental artifacts are intentionally
not included here.

The current version keeps the high-level model path intact and replaces only the
decode recurrent operation.

## Limitations

- Prototype quality, not production-ready.
- Evaluated primarily with `tp-size=1`, one running request, and CUDA graph
  disabled.
- The public repository does not include model checkpoints or generated reports.
- The extension is compiled through `torch.utils.cpp_extension.load` at runtime.
- Further work is needed to validate more batch sizes, multi-request serving,
  CUDA graph compatibility, and other GLA checkpoints.

## License

The project-level license is Apache-2.0, following SGLang. The FLA overlay files
are derived from flash-linear-attention and retain their upstream license notice;
see `THIRD_PARTY_NOTICES.md`.
