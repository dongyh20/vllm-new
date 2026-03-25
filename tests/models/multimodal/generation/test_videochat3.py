# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os

import numpy as np
import pytest
import torch
from PIL import Image
from transformers import AutoConfig, AutoModelForCausalLM, AutoProcessor

from vllm import LLM, SamplingParams
from vllm.multimodal import MULTIMODAL_REGISTRY


MODEL_PATH = os.environ.get("VIDEOCHAT3_MODEL_PATH",
                            "/mnt/castle/dyh/videochat3/videosignal")
MAX_NEW_TOKENS = 8


def _chat_prompt(*query: str) -> str:
    return (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\n"
        f"{''.join(query)}"
        "<|im_end|>\n<|im_start|>assistant\n"
    )


IMAGE_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"
VIDEO_PLACEHOLDER = "<|vision_start|><|video_pad|><|vision_end|>"


def _make_image(width: int, height: int,
                rgb: tuple[int, int, int]) -> Image.Image:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[..., 0] = rgb[0]
    image[..., 1] = rgb[1]
    image[..., 2] = rgb[2]
    return Image.fromarray(image, mode="RGB")


def _make_video(num_frames: int = 8,
                height: int = 224,
                width: int = 320) -> tuple[np.ndarray, dict[str, object]]:
    frames = np.zeros((num_frames, height, width, 3), dtype=np.uint8)
    for frame_idx in range(num_frames):
        frames[frame_idx, :, :, 0] = (frame_idx * 17) % 255
        frames[frame_idx, :, :, 1] = np.linspace(0,
                                                 255,
                                                 width,
                                                 dtype=np.uint8)[None, :]
        frames[frame_idx, :, :, 2] = np.linspace(255,
                                                 0,
                                                 height,
                                                 dtype=np.uint8)[:, None]

    metadata = {
        "total_num_frames": num_frames,
        "fps": 2.0,
        "width": width,
        "height": height,
        "duration": num_frames / 2.0,
        "video_backend": "opencv",
        "frames_indices": list(range(num_frames)),
        "video_start_time": 0.0,
        "clip_start_time": None,
        "clip_end_time": None,
    }
    return frames, metadata


def _build_cases():
    image_a = _make_image(320, 240, (220, 30, 30))
    image_b = _make_image(448, 672, (30, 220, 40))
    single_video, video_metadata = _make_video()

    return {
        "single_image": {
            "prompt": _chat_prompt(
                IMAGE_PLACEHOLDER,
                "Describe this image in a few words.",
            ),
            "hf_kwargs": {
                "images": [image_a],
            },
            "vllm_mm_data": {
                "image": [image_a],
            },
        },
        "single_video": {
            "prompt": _chat_prompt(
                VIDEO_PLACEHOLDER,
                "Describe this video in a few words.",
            ),
            "hf_kwargs": {
                "videos": [single_video],
                "video_metadata": [video_metadata],
            },
            "vllm_mm_data": {
                "video": [(single_video, video_metadata)],
            },
        },
        "multi_image_mixed_resolution": {
            "prompt": _chat_prompt(
                IMAGE_PLACEHOLDER,
                IMAGE_PLACEHOLDER,
                "Describe the two images briefly in order.",
            ),
            "hf_kwargs": {
                "images": [image_a, image_b],
            },
            "vllm_mm_data": {
                "image": [image_a, image_b],
            },
        },
    }


def _get_hf_image_embed_lengths(processor, image_grid_thw: torch.Tensor) -> list[int]:
    merge_length = processor.image_processor.merge_size**2
    return [int(grid.prod().item()) // merge_length for grid in image_grid_thw]


def _concat_tensor_list(tensors: list[torch.Tensor]) -> torch.Tensor:
    return torch.cat(tensors, dim=0) if tensors else torch.empty(0)


def _collect_hf_references(model_path: str) -> dict[str, dict[str, object]]:
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)

    # The official export bakes a non-local `_name_or_path` into the
    # nested vision config. Point both configs back to the local checkpoint
    # directory so remote-code submodules resolve from `model_path`.
    setattr(config, "_name_or_path", model_path)
    if hasattr(config, "vision_config"):
        setattr(config.vision_config, "_name_or_path", model_path)
        setattr(config.vision_config, "name_or_path", model_path)
    if hasattr(config, "text_config"):
        setattr(config.text_config, "_name_or_path", model_path)

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        config=config,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    )
    model = model.eval().to("cuda")

    references: dict[str, dict[str, object]] = {}
    with torch.inference_mode():
        for case_name, case in _build_cases().items():
            inputs = processor(text=[case["prompt"]],
                               return_tensors="pt",
                               **case["hf_kwargs"])
            hf_inputs_cpu = {
                key: value.cpu()
                for key, value in inputs.items() if isinstance(value, torch.Tensor)
            }
            processor_outputs = {
                key: value
                for key, value in hf_inputs_cpu.items()
                if key in ("pixel_values", "image_grid_thw", "pixel_values_videos",
                           "video_grid_thw")
            }
            inputs = {
                key: value.to("cuda") if isinstance(value, torch.Tensor) else value
                for key, value in inputs.items()
            }
            vision_dtype = next(model.model.vision_tower.parameters()).dtype

            if "pixel_values" in inputs:
                raw_vision_features = model.model.vision_tower(
                    pixel_values=inputs["pixel_values"].to(dtype=vision_dtype),
                    grid_thws=inputs["image_grid_thw"],
                )
                projected_features = model.model.multi_modal_projector(
                    raw_vision_features).cpu()
                embeddings = model.model.get_image_features(
                    pixel_values=inputs["pixel_values"],
                    grid_thws=inputs["image_grid_thw"],
                ).cpu()
                embed_lengths = _get_hf_image_embed_lengths(
                    processor, processor_outputs["image_grid_thw"])
            else:
                raw_vision_features = model.model.vision_tower(
                    pixel_values=inputs["pixel_values_videos"].to(
                        dtype=vision_dtype),
                    grid_thws=inputs["video_grid_thw"],
                )
                projected_features = model.model.multi_modal_projector(
                    raw_vision_features).cpu()
                embeddings = model.model.get_video_features(
                    pixel_values_videos=inputs["pixel_values_videos"],
                    video_grid_thw=inputs["video_grid_thw"],
                ).cpu()
                embed_lengths = [embeddings.shape[0]]

            outputs = model.generate(**inputs,
                                     max_new_tokens=MAX_NEW_TOKENS,
                                     do_sample=False)
            input_len = inputs["input_ids"].shape[1]
            references[case_name] = {
                "prompt_token_ids": hf_inputs_cpu["input_ids"][0].tolist(),
                "processor_outputs": processor_outputs,
                "vision_feature_lengths":
                [feature.shape[0] for feature in raw_vision_features],
                "vision_features":
                _concat_tensor_list([feature.cpu() for feature in raw_vision_features]),
                "projected_features":
                projected_features,
                "embeddings": embeddings,
                "embed_lengths": embed_lengths,
                "next_tokens": outputs[0, input_len:input_len +
                                       MAX_NEW_TOKENS].tolist(),
            }

    del model
    torch.cuda.empty_cache()
    return references


def _create_vllm(model_path: str) -> LLM:
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    return LLM(
        model=model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        enforce_eager=True,
        distributed_executor_backend="uni",
        max_model_len=4096,
        limit_mm_per_prompt={
            "image": 4,
            "video": 1,
        },
    )


def _collect_vllm_references(model_path: str) -> dict[str, dict[str, object]]:
    llm = _create_vllm(model_path)
    sampling_params = SamplingParams(temperature=0.0,
                                     max_tokens=MAX_NEW_TOKENS)

    mm_processor = MULTIMODAL_REGISTRY.create_processor(
        llm.llm_engine.model_config,
        tokenizer=llm.get_tokenizer(),
    )

    actual: dict[str, dict[str, object]] = {}
    for case_name, case in _build_cases().items():
        mm_inputs = mm_processor.apply(
            prompt=case["prompt"],
            mm_data=case["vllm_mm_data"],
            hf_processor_mm_kwargs={},
            tokenization_kwargs={"truncation": False},
        )
        mm_kwargs = mm_inputs["mm_kwargs"].get_data()
        processor_outputs = {
            key: value.cpu()
            for key, value in mm_kwargs.items() if isinstance(value, torch.Tensor)
        }

        def get_mm_embeddings(model):
            with torch.no_grad():
                param = next(model.parameters())
                kwargs = {
                    key: value.to(param.device)
                    for key, value in processor_outputs.items()
                }
                if "pixel_values" in kwargs:
                    raw_vision_features = model.vision_tower(
                        pixel_values=kwargs["pixel_values"],
                        grid_thws=kwargs["image_grid_thw"],
                    )
                else:
                    raw_vision_features = model.vision_tower(
                        pixel_values=kwargs["pixel_values_videos"],
                        grid_thws=kwargs["video_grid_thw"],
                    )
                projected_features = model.multi_modal_projector(
                    raw_vision_features).cpu()
                embeddings = model.get_multimodal_embeddings(**kwargs)
                if isinstance(embeddings, torch.Tensor):
                    embedding_list = [embeddings.cpu()]
                else:
                    embedding_list = [embed.cpu() for embed in embeddings]
                return {
                    "vision_feature_lengths":
                    [feature.shape[0] for feature in raw_vision_features],
                    "vision_features":
                    _concat_tensor_list([feature.cpu() for feature in raw_vision_features]),
                    "projected_features":
                    projected_features,
                    "embeddings":
                    embedding_list,
                }

        mm_debug = llm.apply_model(get_mm_embeddings)[0]
        embedding_list = mm_debug["embeddings"]

        outputs = llm.generate([{
            "prompt": case["prompt"],
            "multi_modal_data": case["vllm_mm_data"],
        }], sampling_params)
        actual[case_name] = {
            "prompt_token_ids": mm_inputs["prompt_token_ids"],
            "processor_outputs": processor_outputs,
            "vision_feature_lengths": mm_debug["vision_feature_lengths"],
            "vision_features": mm_debug["vision_features"],
            "projected_features": mm_debug["projected_features"],
            "embeddings": embedding_list,
            "next_tokens": outputs[0].outputs[0].token_ids[:MAX_NEW_TOKENS],
        }

    del llm
    return actual


@pytest.mark.skipif(not torch.cuda.is_available(),
                    reason="VideoChat3 parity test requires CUDA")
def test_videochat3_local_parity():
    if not os.path.isdir(MODEL_PATH):
        pytest.skip(
            f"Local VideoChat3 checkpoint not found at {MODEL_PATH!r}. "
            "Set VIDEOCHAT3_MODEL_PATH to run this test.")

    expected = _collect_hf_references(MODEL_PATH)
    actual = _collect_vllm_references(MODEL_PATH)

    for case_name in expected:
        expected_case = expected[case_name]
        actual_case = actual[case_name]

        assert actual_case["prompt_token_ids"] == expected_case[
            "prompt_token_ids"]

        expected_outputs = expected_case["processor_outputs"]
        actual_outputs = actual_case["processor_outputs"]
        assert expected_outputs.keys() == actual_outputs.keys()
        for key in expected_outputs:
            expected_tensor = expected_outputs[key]
            actual_tensor = actual_outputs[key]
            if torch.is_floating_point(expected_tensor):
                torch.testing.assert_close(
                    actual_tensor,
                    expected_tensor.to(actual_tensor.dtype),
                    rtol=1e-2,
                    atol=1e-2,
                )
            else:
                torch.testing.assert_close(actual_tensor,
                                           expected_tensor,
                                           rtol=0,
                                           atol=0)

        expected_embeddings = expected_case["embeddings"]
        actual_embeddings = actual_case["embeddings"]
        expected_lengths = expected_case["embed_lengths"]

        assert actual_case["vision_feature_lengths"] == expected_case[
            "vision_feature_lengths"]
        torch.testing.assert_close(actual_case["vision_features"],
                                   expected_case["vision_features"],
                                   rtol=1e-2,
                                   atol=1e-2)
        torch.testing.assert_close(actual_case["projected_features"],
                                   expected_case["projected_features"],
                                   rtol=1e-2,
                                   atol=1e-2)

        assert len(actual_embeddings) == len(expected_lengths)
        for actual_embed, expected_len in zip(actual_embeddings,
                                              expected_lengths):
            assert actual_embed.shape[0] == expected_len

        torch.testing.assert_close(torch.cat(actual_embeddings, dim=0),
                                   expected_embeddings,
                                   rtol=1e-2,
                                   atol=1e-2)

        assert actual_case["next_tokens"] == expected_case["next_tokens"]
