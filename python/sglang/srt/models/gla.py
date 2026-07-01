# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0
"""Native SGLang wrapper for fla-hub GLA models.

This is intentionally narrow for the async-state-write prototype:
single-rank, single-request decode, using FLA modules for the GLA block math.
It is registered as a native SGLang model so the server can start without
``--model-impl transformers``.
"""

from __future__ import annotations

from contextlib import contextmanager
from collections.abc import Iterable
from typing import Optional

import torch
from torch import nn

from sglang.srt.distributed import get_tensor_model_parallel_world_size
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.weight_utils import default_weight_loader


@contextmanager
def gla_nvtx_range(name: str):
    if torch.cuda.is_available():
        torch.cuda.nvtx.range_push(name)
        try:
            yield
        finally:
            torch.cuda.nvtx.range_pop()
    else:
        yield


class GLAForCausalLM(nn.Module):
    packed_modules_mapping = {}

    def __init__(
        self,
        config,
        quant_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if get_tensor_model_parallel_world_size() != 1:
            raise NotImplementedError("Native GLA prototype currently supports tp_size=1")
        if quant_config is not None:
            raise NotImplementedError("Native GLA prototype does not support quantization")

        from fla.models.gla.modeling_gla import GLAModel

        self.config = config
        self.model = GLAModel(config)
        for layer_idx, block in enumerate(getattr(self.model, "layers", [])):
            attn = getattr(block, "attn", None)
            if attn is not None and getattr(attn, "layer_idx", None) is None:
                attn.layer_idx = layer_idx
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.logits_processor = LogitsProcessor(config=config)
        self._cache_by_req_pool_idx: dict[int, object] = {}

    def _get_req_pool_idx(self, forward_batch: ForwardBatch) -> int:
        req_pool_indices = getattr(forward_batch, "req_pool_indices", None)
        if req_pool_indices is None or req_pool_indices.numel() != 1:
            raise NotImplementedError(
                "Native GLA prototype currently supports exactly one running request"
            )
        return int(req_pool_indices.detach().cpu().item())

    def _should_reset_cache(self, req_pool_idx: int, positions: torch.Tensor) -> bool:
        if req_pool_idx not in self._cache_by_req_pool_idx:
            return True
        flat_positions = positions.detach().reshape(-1)
        return flat_positions.numel() > 0 and int(flat_positions[0].item()) == 0

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        inputs_embeds: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        req_pool_idx = self._get_req_pool_idx(forward_batch)
        reset_cache = self._should_reset_cache(req_pool_idx, positions)
        if reset_cache:
            self._cache_by_req_pool_idx.pop(req_pool_idx, None)
        past_key_values = self._cache_by_req_pool_idx.get(req_pool_idx)

        if input_ids is not None:
            model_input_ids = input_ids.reshape(1, -1)
        else:
            model_input_ids = None
        model_inputs_embeds = (
            inputs_embeds.reshape(1, inputs_embeds.shape[0], inputs_embeds.shape[-1])
            if inputs_embeds is not None
            else None
        )

        is_decode_step = (
            past_key_values is not None
            and input_ids is not None
            and input_ids.numel() == 1
        )
        with gla_nvtx_range("decode_step" if is_decode_step else "prefill_step"):
            outputs = self.model(
                input_ids=model_input_ids,
                inputs_embeds=model_inputs_embeds,
                past_key_values=past_key_values,
                use_cache=True,
                return_dict=False,
            )
        hidden_states = outputs[0]
        if len(outputs) > 1 and outputs[1] is not None:
            self._cache_by_req_pool_idx[req_pool_idx] = outputs[1]

        return self.logits_processor(
            input_ids,
            hidden_states.reshape(-1, hidden_states.shape[-1]),
            self.lm_head,
            forward_batch,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        for args in weights:
            name, loaded_weight = args[:2]
            if name.endswith(".rotary_emb.inv_freq"):
                continue
            if name not in params_dict:
                continue
            param = params_dict[name]
            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            weight_loader(param, loaded_weight)
            loaded_params.add(name)
        return loaded_params


EntryClass = GLAForCausalLM
