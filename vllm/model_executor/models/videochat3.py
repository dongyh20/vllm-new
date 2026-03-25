# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only VideoChat3 model compatible with HuggingFace weights."""

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BatchFeature
from transformers.activations import ACT2FN

from vllm.attention.layer import check_upstream_fa_availability
from vllm.config import VllmConfig
from vllm.model_executor.models.qwen3_vl import Qwen3LLMForCausalLM
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import (MultiModalDataDict, MultiModalFieldConfig,
                                    MultiModalKwargsItems, VideoItem)
from vllm.multimodal.parse import MultiModalDataItems, MultiModalDataParser
from vllm.multimodal.processing import (BaseMultiModalProcessor,
                                        BaseProcessingInfo, PromptReplacement,
                                        PromptUpdate, PromptUpdateDetails)
from vllm.multimodal.profiling import BaseDummyInputsBuilder
from vllm.sequence import IntermediateTensors
from vllm.utils import is_list_of

from .interfaces import SupportsMultiModal, SupportsPP
from .utils import (AutoWeightsLoader, WeightsMapper, maybe_prefix,
                    merge_multimodal_embeddings)


def get_1d_sincos_pos_embed_from_grid(embed_dim: int,
                                      pos: np.ndarray) -> np.ndarray:
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float32)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega
    pos = pos.reshape(-1)
    out = np.einsum("m,d->md", pos, omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


class VideoChat3InterpPosEmb(nn.Module):

    def __init__(self,
                 height: int,
                 width: int,
                 max_clip_length: int,
                 dim: int,
                 interpolation_mode: str = "bicubic") -> None:
        super().__init__()
        self.interpolation_mode = interpolation_mode
        self.weight = nn.Parameter(torch.empty(height, width, dim))
        self.time_weight = nn.Parameter(torch.empty(max_clip_length, 1, dim))
        self.dim = dim
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.weight)
        initial_time_weight = torch.from_numpy(
            get_1d_sincos_pos_embed_from_grid(
                self.dim, np.arange(self.time_weight.size(0),
                                    dtype=np.float32))).float().unsqueeze(1)
        with torch.no_grad():
            self.time_weight.copy_(initial_time_weight)

    def forward(self, x: torch.Tensor, grid_thws: torch.Tensor) -> torch.Tensor:
        pos_embs: list[torch.Tensor] = []
        for t, h, w in grid_thws.tolist():
            if (h, w) == self.weight.shape[:-1]:
                pos_emb_2d = self.weight.flatten(end_dim=1)
            else:
                pos_emb_2d = F.interpolate(
                    self.weight.permute(2, 0, 1).unsqueeze(0),
                    size=(h, w),
                    mode=self.interpolation_mode,
                ).squeeze(0).permute(1, 2, 0).flatten(end_dim=1)

            if t == 1:
                pos_emb_3d = pos_emb_2d
            else:
                pos_emb_3d = pos_emb_2d.unsqueeze(0).repeat(t, 1, 1) \
                    + self.time_weight[:t]

            pos_embs.append(pos_emb_3d.reshape(-1, pos_emb_3d.shape[-1]))

        return x + torch.cat(pos_embs, dim=0)


class VideoChat3VisionPatchEmbed(nn.Module):

    def __init__(self,
                 out_dim: int,
                 in_dim: int = 3,
                 patch_size: Union[int, tuple[int, int]] = (14, 14),
                 pos_emb_height: int = 14,
                 pos_emb_width: int = 14,
                 max_clip_length: int = 4) -> None:
        super().__init__()
        if isinstance(patch_size, int):
            patch_size = (patch_size, patch_size)
        self.patch_size = patch_size
        self.in_dim = in_dim
        self.proj = nn.Conv2d(in_dim,
                              out_dim,
                              kernel_size=patch_size,
                              stride=patch_size)
        self.pos_emb = VideoChat3InterpPosEmb(pos_emb_height, pos_emb_width,
                                              max_clip_length, out_dim)

    def forward(self, x: torch.Tensor, grid_thws: torch.Tensor) -> torch.Tensor:
        x = x.view(-1, self.in_dim, self.patch_size[0], self.patch_size[1])
        x = self.proj(x).view(x.size(0), -1)
        return self.pos_emb(x, grid_thws)


class Rope2DPosEmb(nn.Module):

    def __init__(self,
                 dim: int,
                 max_height: int,
                 max_width: int,
                 theta_base: float = 10000.0) -> None:
        super().__init__()
        assert dim % 4 == 0
        self.dim = dim
        self.max_height = max_height
        self.max_width = max_width
        self.theta_base = theta_base
        self.freqs_cis: Optional[torch.Tensor] = None

    def _precompute_freqs_cis(self, device: torch.device) -> torch.Tensor:
        flat_pos = torch.arange(0,
                                self.max_height * self.max_width,
                                device=device,
                                dtype=torch.float32)
        x_pos = flat_pos % self.max_width
        y_pos = flat_pos // self.max_width
        dim_range = torch.arange(0, self.dim, 4,
                                 device=device,
                                 dtype=torch.float32)[:(self.dim // 4)]
        freqs = 1.0 / (self.theta_base**(dim_range / self.dim))
        x_freqs = torch.outer(x_pos, freqs)
        y_freqs = torch.outer(y_pos, freqs)
        x_cis = torch.polar(torch.ones_like(x_freqs), x_freqs)
        y_cis = torch.polar(torch.ones_like(y_freqs), y_freqs)
        return torch.cat([x_cis.unsqueeze(-1), y_cis.unsqueeze(-1)],
                         dim=-1).reshape(self.max_height, self.max_width, -1)

    def get_freqs_cis(self, grid_thws: torch.Tensor) -> torch.Tensor:
        if self.freqs_cis is None or self.freqs_cis.device != grid_thws.device:
            self.freqs_cis = self._precompute_freqs_cis(grid_thws.device)

        return torch.cat([
            self.freqs_cis[:h, :w].reshape(-1, self.dim // 2).repeat(t, 1)
            for t, h, w in grid_thws.tolist()
        ],
                         dim=0)


class VideoChat3VisionMLP(nn.Module):

    def __init__(self, dims: list[int], activation: Any, bias: bool = True):
        super().__init__()
        assert len(dims) == 3
        self.fc0 = nn.Linear(dims[0], dims[1], bias=bias)
        self.fc1 = nn.Linear(dims[1], dims[2], bias=bias)
        self.activation = activation
        for layer in (self.fc0, self.fc1):
            nn.init.trunc_normal_(layer.weight,
                                  std=math.sqrt(2 / layer.in_features))
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc1(self.activation(self.fc0(x)))


def _packed_attention_mask(cu_seqlens: torch.Tensor) -> torch.Tensor:
    seq_len = int(cu_seqlens[-1].item())
    mask = torch.full((1, seq_len, seq_len),
                      torch.finfo(torch.float32).min,
                      device=cu_seqlens.device,
                      dtype=torch.float32)
    for i in range(1, len(cu_seqlens)):
        start = int(cu_seqlens[i - 1].item())
        end = int(cu_seqlens[i].item())
        mask[..., start:end, start:end] = 0
    return mask


def flash_attention_2(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                      q_cu_seqlens: torch.Tensor,
                      k_cu_seqlens: torch.Tensor) -> torch.Tensor:
    from flash_attn import flash_attn_varlen_func

    max_seqlen_q = int((q_cu_seqlens[1:] - q_cu_seqlens[:-1]).max().item())
    max_seqlen_k = int((k_cu_seqlens[1:] - k_cu_seqlens[:-1]).max().item())
    out = flash_attn_varlen_func(q,
                                 k,
                                 v,
                                 q_cu_seqlens,
                                 k_cu_seqlens,
                                 max_seqlen_q,
                                 max_seqlen_k,
                                 causal=False)
    return out.flatten(start_dim=-2)


def sdpa_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                   q_cu_seqlens: torch.Tensor,
                   _k_cu_seqlens: torch.Tensor) -> torch.Tensor:
    mask = _packed_attention_mask(q_cu_seqlens)
    attn_output = F.scaled_dot_product_attention(q.transpose(0, 1),
                                                 k.transpose(0, 1),
                                                 v.transpose(0, 1),
                                                 attn_mask=mask,
                                                 dropout_p=0.0)
    return attn_output.transpose(0, 1).reshape(q.shape[0], -1)


def eager_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                    q_cu_seqlens: torch.Tensor,
                    _k_cu_seqlens: torch.Tensor) -> torch.Tensor:
    mask = _packed_attention_mask(q_cu_seqlens).to(dtype=q.dtype)
    q = q.transpose(0, 1)
    k = k.transpose(0, 1)
    v = v.transpose(0, 1)
    attn_weight = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    attn_weight = torch.softmax(attn_weight + mask,
                                dim=-1,
                                dtype=torch.float32).to(q.dtype)
    return (attn_weight @ v).transpose(0, 1).reshape(q.shape[1], -1)


def apply_rope(xq: torch.Tensor, xk: torch.Tensor,
               freqs_cis: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    freqs_cis = freqs_cis.unsqueeze(-2)
    xq_ = torch.view_as_complex(xq.float().view(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().view(*xk.shape[:-1], -1, 2))
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(-2)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(-2)
    return xq_out.type_as(xq), xk_out.type_as(xk)


class VideoChat3VisionLayer(nn.Module):

    def __init__(self,
                 num_heads: int,
                 hidden_dim: int,
                 mlp_dim: int,
                 *,
                 attn_impl: str = "eager",
                 activation: Any = F.gelu,
                 attn_bias: bool = False) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.hidden_dim = hidden_dim
        self.hidden_size_per_attention_head = hidden_dim // num_heads
        self.attn_impl = attn_impl
        self.norm0 = nn.LayerNorm(hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.mlp = VideoChat3VisionMLP([hidden_dim, mlp_dim, hidden_dim],
                                       activation)
        self.wqkv = nn.Linear(hidden_dim, hidden_dim * 3, bias=attn_bias)
        self.wo = nn.Linear(hidden_dim, hidden_dim, bias=attn_bias)

    def attention_qkvpacked(self, x: torch.Tensor, cu_seqlens: torch.Tensor,
                            rope_freqs_cis: torch.Tensor) -> torch.Tensor:
        xqkv = self.wqkv(x)
        xqkv = xqkv.view(*xqkv.shape[:-1], 3, self.num_heads,
                         self.hidden_size_per_attention_head)
        xq, xk, xv = torch.unbind(xqkv, dim=-3)
        xq, xk = apply_rope(xq, xk, rope_freqs_cis)

        attn_impl = self.attn_impl
        if attn_impl == "flash_attention_2" and not check_upstream_fa_availability(
                x.dtype):
            attn_impl = "sdpa"

        if attn_impl == "flash_attention_2":
            try:
                attn_out = flash_attention_2(xq, xk, xv, cu_seqlens,
                                             cu_seqlens)
            except (ImportError, OSError):
                print("flash_attention_2 is not available, using sdpa")
                attn_out = sdpa_attention(xq, xk, xv, cu_seqlens, cu_seqlens)
        elif attn_impl == "sdpa":
            attn_out = sdpa_attention(xq, xk, xv, cu_seqlens, cu_seqlens)
        else:
            print("eager_attention is not available, using sdpa")
            attn_out = eager_attention(xq, xk, xv, cu_seqlens, cu_seqlens)

        return self.wo(attn_out)

    def forward(self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor,
                rope_freqs_cis: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.norm0(hidden_states)
        hidden_states = residual + self.attention_qkvpacked(
            hidden_states, cu_seqlens, rope_freqs_cis)
        residual = hidden_states
        hidden_states = self.mlp(self.norm1(hidden_states))
        return residual + hidden_states


class VideoChat3VisionEncoder(nn.Module):

    def __init__(self, hidden_dim: int, num_layers: int,
                 block_cfg: dict[str, Any]) -> None:
        super().__init__()
        self.rope_2d = Rope2DPosEmb(block_cfg["hidden_dim"] //
                                    block_cfg["num_heads"], 1024, 1024)
        self.blocks = nn.ModuleList(
            [VideoChat3VisionLayer(**block_cfg) for _ in range(num_layers)])
        self.final_layernorm = nn.LayerNorm(hidden_dim)

    def forward(self, hidden_states: torch.Tensor,
                grid_thws: torch.Tensor) -> torch.Tensor:
        rope_freqs_cis = self.rope_2d.get_freqs_cis(grid_thws)
        lengths = torch.cat(
            (torch.zeros(1, device=hidden_states.device, dtype=grid_thws.dtype),
             grid_thws[:, 0] * grid_thws[:, 1] * grid_thws[:, 2]))
        cu_seqlens = lengths.cumsum(dim=0, dtype=torch.int32)
        for block in self.blocks:
            hidden_states = block(hidden_states, cu_seqlens, rope_freqs_cis)
        return self.final_layernorm(hidden_states)


def patch_merger(x: torch.Tensor, grid_thws: torch.Tensor,
                 merge_kernel_size: Sequence[int]) -> list[torch.Tensor]:
    d_model = x.size(-1)
    outputs: list[torch.Tensor] = []
    pre_sum = 0
    kernel_height, kernel_width = merge_kernel_size

    for t, h, w in grid_thws.tolist():
        seq = x[pre_sum:pre_sum + t * h * w]
        new_height, new_width = h // kernel_height, w // kernel_width
        reshaped_seq = seq.view(t, new_height, kernel_height, new_width,
                                kernel_width, d_model)
        reshaped_seq = reshaped_seq.permute(0, 1, 3, 2, 4, 5).contiguous().mean(
            dim=0)
        outputs.append(
            reshaped_seq.view(new_height * new_width,
                              kernel_height * kernel_width, -1))
        pre_sum += t * h * w

    return outputs


class VideoChat3VisionModel(nn.Module):

    def __init__(self, config: Any) -> None:
        super().__init__()
        self.config = config
        self.patch_embed = VideoChat3VisionPatchEmbed(
            out_dim=config.hidden_size,
            patch_size=config.patch_size,
            pos_emb_height=config.init_pos_emb_height,
            pos_emb_width=config.init_pos_emb_width,
            max_clip_length=config.temporal_merge_size,
        )
        self.encoder = VideoChat3VisionEncoder(
            hidden_dim=config.hidden_size,
            num_layers=config.num_hidden_layers,
            block_cfg={
                "num_heads": config.num_attention_heads,
                "hidden_dim": config.hidden_size,
                "mlp_dim": config.intermediate_size,
                "activation": ACT2FN["gelu_pytorch_tanh"],
                "attn_bias": True,
                "attn_impl": getattr(config, "attn_impl", "sdpa"),
            },
        )

    def split_grid_thws_clip_by_clip(self,
                                     grid_thws: torch.Tensor) -> torch.Tensor:
        tmp_thw_list: list[list[int]] = []
        temporal_merge_size = self.config.temporal_merge_size
        for t, h, w in grid_thws.tolist():
            if t > temporal_merge_size:
                remaining = t
                while remaining > temporal_merge_size:
                    tmp_thw_list.append([temporal_merge_size, h, w])
                    remaining -= temporal_merge_size
                if remaining:
                    tmp_thw_list.append([remaining, h, w])
            else:
                tmp_thw_list.append([t, h, w])
        return torch.tensor(tmp_thw_list,
                            device=grid_thws.device,
                            dtype=grid_thws.dtype)

    def forward(self, pixel_values: torch.Tensor,
                grid_thws: torch.Tensor) -> list[torch.Tensor]:
        grid_thws = self.split_grid_thws_clip_by_clip(grid_thws)
        hidden_states = self.patch_embed(pixel_values, grid_thws)
        hidden_states = self.encoder(hidden_states, grid_thws)
        return patch_merger(hidden_states, grid_thws,
                            self.config.merge_kernel_size)


class VideoChat3MultiModalProjector(nn.Module):

    def __init__(self, config: Any) -> None:
        super().__init__()
        vision_hidden_size = config.vision_config.hidden_size
        merge_kernel_size = config.vision_config.merge_kernel_size
        self.hidden_size = vision_hidden_size * merge_kernel_size[0] * \
            merge_kernel_size[1]
        text_hidden_size = config.text_config.hidden_size
        self.pre_norm = nn.LayerNorm(vision_hidden_size, eps=1e-5)
        self.linear_1 = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
        self.act = nn.GELU()
        self.linear_2 = nn.Linear(self.hidden_size,
                                  text_hidden_size,
                                  bias=True)

    def forward(self, image_features: Union[torch.Tensor,
                                            list[torch.Tensor]]) -> torch.Tensor:
        if isinstance(image_features, list):
            image_features = torch.cat(image_features, dim=0)
        hidden_states = self.pre_norm(image_features).view(-1, self.hidden_size)
        hidden_states = self.linear_1(hidden_states)
        hidden_states = self.act(hidden_states)
        return self.linear_2(hidden_states)


class VideoChat3ProcessingInfo(BaseProcessingInfo):

    def get_supported_mm_limits(self) -> Mapping[str, Optional[int]]:
        return {"image": None, "video": None}

    def get_image_processor(self, **kwargs: object) -> Any:
        return self.get_hf_processor(**kwargs).image_processor

    def get_video_processor(self, **kwargs: object) -> Any:
        return self.get_hf_processor(**kwargs).video_processor


class VideoChat3DummyInputsBuilder(
        BaseDummyInputsBuilder[VideoChat3ProcessingInfo]):

    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        image_token = "<|vision_start|><|image_pad|><|vision_end|>"
        video_token = "<|vision_start|><|video_pad|><|vision_end|>"
        return image_token * mm_counts.get("image", 0) + video_token * \
            mm_counts.get("video", 0)

    def get_dummy_mm_data(self, seq_len: int,
                          mm_counts: Mapping[str, int]) -> MultiModalDataDict:
        del seq_len
        num_images = mm_counts.get("image", 0)
        num_videos = mm_counts.get("video", 0)
        video = np.full((4, 224, 224, 3), 255, dtype=np.uint8)
        return {
            "image": self._get_dummy_images(width=224,
                                            height=224,
                                            num_images=num_images),
            "video": [(video.copy(), {
                "fps": 2.0,
                "duration": 2.0,
                "total_num_frames": 4,
                "frames_indices": [0, 1, 2, 3],
                "video_backend": "opencv",
            }) for _ in range(num_videos)],
        }


class VideoChat3MultiModalProcessor(
        BaseMultiModalProcessor[VideoChat3ProcessingInfo]):

    def _get_data_parser(self) -> MultiModalDataParser:
        return MultiModalDataParser(video_needs_metadata=True)

    def _call_hf_processor(
        self,
        prompt: str,
        mm_data: Mapping[str, object],
        mm_kwargs: Mapping[str, object],
        tok_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        mm_data = dict(mm_data)

        videos = mm_data.get("videos")
        if isinstance(videos, list) and videos and is_list_of(videos, tuple):
            video_arrays = []
            video_metadata = []
            for video_item in videos:
                video_array, metadata = video_item
                video_arrays.append(video_array)
                video_metadata.append(metadata)
            mm_data["videos"] = video_arrays
            mm_data["video_metadata"] = video_metadata

        return super()._call_hf_processor(prompt, mm_data, mm_kwargs,
                                          tok_kwargs)

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        del hf_processor_mm_kwargs
        image_grid_thw = hf_inputs.get("image_grid_thw", torch.empty((0, 3)))
        video_grid_thw = hf_inputs.get("video_grid_thw", torch.empty((0, 3)))
        return {
            "pixel_values":
            MultiModalFieldConfig.flat_from_sizes("image",
                                                  image_grid_thw.prod(-1)),
            "image_grid_thw":
            MultiModalFieldConfig.batched("image"),
            "pixel_values_videos":
            MultiModalFieldConfig.flat_from_sizes("video",
                                                  video_grid_thw.prod(-1)),
            "video_grid_thw":
            MultiModalFieldConfig.batched("video"),
        }

    def _calculate_timestamps(self, metadata: Mapping[str, Any],
                              temporal_merge_size: int) -> list[float]:
        fps = metadata["fps"]
        frame_indices = metadata["frames_indices"]
        timestamps = [frame_idx / fps for frame_idx in frame_indices]
        out = []
        for i in range(0, len(timestamps), temporal_merge_size):
            last_idx = min(i + temporal_merge_size - 1, len(timestamps) - 1)
            out.append((timestamps[i] + timestamps[last_idx]) / 2)
        return out

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, Any],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        processor = self.info.get_hf_processor(**hf_processor_mm_kwargs)
        image_processor = processor.image_processor
        video_processor = processor.video_processor
        tokenizer = self.info.get_tokenizer()
        hf_config = self.info.get_hf_config()
        merge_length = image_processor.merge_size**2

        def get_image_replacement(item_idx: int):
            out_item = out_mm_kwargs["image"][item_idx]
            grid_thw = out_item["image_grid_thw"].data
            assert isinstance(grid_thw, torch.Tensor)
            num_tokens = int(grid_thw.prod().item()) // merge_length
            return [hf_config.image_token_id] * num_tokens

        def get_video_replacement(item_idx: int):
            out_item = out_mm_kwargs["video"][item_idx]
            grid_thw = out_item["video_grid_thw"].data
            assert isinstance(grid_thw, torch.Tensor)

            _video, metadata = mm_items["video"][item_idx]
            timestamps = self._calculate_timestamps(
                metadata, video_processor.temporal_merge_size)
            frame_token_count = int(grid_thw[1:].prod().item()) // merge_length

            placeholder: list[int] = []
            for timestamp in timestamps:
                placeholder.extend(
                    tokenizer.encode(f"<{timestamp:.1f} seconds>",
                                     add_special_tokens=False))
                placeholder.extend([hf_config.vision_start_token_id])
                placeholder.extend([hf_config.video_token_id] *
                                   frame_token_count)
                placeholder.extend([hf_config.vision_end_token_id])
            return PromptUpdateDetails.select_token_id(placeholder,
                                                       hf_config.video_token_id)

        return [
            PromptReplacement(modality="image",
                              target=processor.image_token,
                              replacement=get_image_replacement),
            PromptReplacement(
                modality="video",
                target="<|vision_start|><|video_pad|><|vision_end|>",
                replacement=get_video_replacement,
            ),
        ]


@MULTIMODAL_REGISTRY.register_processor(VideoChat3MultiModalProcessor,
                                        info=VideoChat3ProcessingInfo,
                                        dummy_inputs=VideoChat3DummyInputsBuilder)
class VideoChat3ForConditionalGeneration(nn.Module, SupportsMultiModal,
                                         SupportsPP):
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "model.vision_tower.": "vision_tower.",
            "model.multi_modal_projector.": "multi_modal_projector.",
            "model.language_model.": "language_model.model.",
            "lm_head.": "language_model.lm_head.",
        })

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> Optional[str]:
        del i
        if modality.startswith("image"):
            return "<|vision_start|><|image_pad|><|vision_end|>"
        if modality.startswith("video"):
            return "<|vision_start|><|video_pad|><|vision_end|>"
        raise ValueError("Only image or video modality is supported")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
        super().__init__()
        config = vllm_config.model_config.hf_config
        multimodal_config = vllm_config.model_config.multimodal_config
        self.dtype = vllm_config.model_config.dtype
        self.config = config
        self.multimodal_config = multimodal_config

        if multimodal_config and not multimodal_config.get_limit_per_prompt(
                "image") and not multimodal_config.get_limit_per_prompt("video"):
            self.vision_tower = None
            self.multi_modal_projector = None
        else:
            self.vision_tower = VideoChat3VisionModel(config.vision_config)
            self.multi_modal_projector = VideoChat3MultiModalProjector(config)
            self.vision_tower.to(dtype=self.dtype)
            self.multi_modal_projector.to(dtype=self.dtype)

        self.language_model = Qwen3LLMForCausalLM(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "language_model"),
        )
        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors)

    def _validate_and_reshape_mm_tensor(self, mm_input: object,
                                        name: str) -> torch.Tensor:
        if not isinstance(mm_input, (torch.Tensor, list)):
            raise ValueError(f"Incorrect type of {name}: {type(mm_input)}")
        if isinstance(mm_input, torch.Tensor):
            if mm_input.ndim == 2:
                return mm_input
            if mm_input.ndim == 3:
                return torch.cat(list(mm_input), dim=0)
            raise ValueError(f"{name} should be 2D or batched 3D tensor, got "
                             f"shape={tuple(mm_input.shape)}")
        if not mm_input:
            return torch.empty(0)
        if not is_list_of(mm_input, torch.Tensor):
            raise ValueError(f"Incorrect list type for {name}")
        return torch.cat(mm_input, dim=0)

    def _parse_and_validate_image_input(
            self, **kwargs: object) -> Optional[tuple[torch.Tensor,
                                                      torch.Tensor]]:
        pixel_values = kwargs.pop("pixel_values", None)
        image_grid_thw = kwargs.pop("image_grid_thw", None)
        if pixel_values is None:
            return None
        pixel_values = self._validate_and_reshape_mm_tensor(
            pixel_values, "image pixel values")
        image_grid_thw = self._validate_and_reshape_mm_tensor(
            image_grid_thw, "image grid_thw")
        return pixel_values, image_grid_thw

    def _parse_and_validate_video_input(
            self, **kwargs: object) -> Optional[tuple[torch.Tensor,
                                                      torch.Tensor]]:
        pixel_values_videos = kwargs.pop("pixel_values_videos", None)
        video_grid_thw = kwargs.pop("video_grid_thw", None)
        if pixel_values_videos is None:
            return None
        pixel_values_videos = self._validate_and_reshape_mm_tensor(
            pixel_values_videos, "video pixel values")
        video_grid_thw = self._validate_and_reshape_mm_tensor(
            video_grid_thw, "video grid_thw")
        return pixel_values_videos, video_grid_thw

    def _project_vision_features(
            self, pixel_values: torch.Tensor,
            grid_thw: torch.Tensor) -> tuple[torch.Tensor, ...]:
        assert self.vision_tower is not None
        assert self.multi_modal_projector is not None
        pixel_values = pixel_values.to(dtype=self.dtype)
        vision_features = self.vision_tower(pixel_values=pixel_values,
                                            grid_thws=grid_thw)

        temporal_merge_size = self.config.vision_config.temporal_merge_size
        num_clip_groups = [
            (int(t.item()) + temporal_merge_size - 1) // temporal_merge_size
            for t in grid_thw[:, 0]
        ]

        grouped_features: list[torch.Tensor] = []
        start_idx = 0
        for num_clips in num_clip_groups:
            grouped_features.append(
                self.multi_modal_projector(
                    vision_features[start_idx:start_idx + num_clips]))
            start_idx += num_clips

        return tuple(grouped_features)

    def get_multimodal_embeddings(self,
                                  **kwargs: object) -> tuple[torch.Tensor,
                                                             ...]:
        image_input = self._parse_and_validate_image_input(**kwargs)
        video_input = self._parse_and_validate_video_input(**kwargs)

        if image_input is not None:
            pixel_values, image_grid_thw = image_input
            return self._project_vision_features(
                pixel_values, image_grid_thw)
        if video_input is not None:
            pixel_values_videos, video_grid_thw = video_input
            return self._project_vision_features(
                pixel_values_videos, video_grid_thw)
        return ()

    def get_language_model(self) -> torch.nn.Module:
        return self.language_model

    def get_input_embeddings(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: Optional[tuple[torch.Tensor, ...]] = None,
    ) -> torch.Tensor:
        inputs_embeds = self.language_model.get_input_embeddings(input_ids)
        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return inputs_embeds

        if (input_ids == self.config.image_token_id).any():
            inputs_embeds = merge_multimodal_embeddings(
                input_ids,
                inputs_embeds,
                multimodal_embeddings,
                self.config.image_token_id,
            )
        elif (input_ids == self.config.video_token_id).any():
            inputs_embeds = merge_multimodal_embeddings(
                input_ids,
                inputs_embeds,
                multimodal_embeddings,
                self.config.video_token_id,
            )

        return inputs_embeds

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: Optional[IntermediateTensors] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        **kwargs: object,
    ) -> Union[torch.Tensor, IntermediateTensors]:
        if intermediate_tensors is not None:
            inputs_embeds = None
        elif inputs_embeds is None:
            multimodal_embeddings = self.get_multimodal_embeddings(**kwargs)
            if multimodal_embeddings:
                inputs_embeds = self.get_input_embeddings(
                    input_ids, multimodal_embeddings)
                input_ids = None

        return self.language_model.model(input_ids=input_ids,
                                         positions=positions,
                                         intermediate_tensors=
                                         intermediate_tensors,
                                         inputs_embeds=inputs_embeds)

    def compute_logits(self,
                       hidden_states: torch.Tensor) -> Optional[torch.Tensor]:
        return self.language_model.compute_logits(hidden_states)

    def load_weights(self, weights: Iterable[tuple[str,
                                                   torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
