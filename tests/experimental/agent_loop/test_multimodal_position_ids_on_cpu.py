# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import BatchFeature, PreTrainedTokenizerFast
from transformers.processing_utils import ProcessorMixin

from verl.experimental.agent_loop.agent_loop import AgentLoopWorker


def test_compute_position_ids_accepts_processor_rope_kwargs_hook():
    class Processor:
        def get_rope_index_kwargs(self, multi_modal_inputs):
            return {"audio_seqlens": multi_modal_inputs["feature_attention_mask"].sum(-1)}

        def get_rope_index(
            self,
            *,
            input_ids,
            attention_mask,
            image_grid_thw,
            video_grid_thw,
            audio_seqlens,
        ):
            del attention_mask, image_grid_thw, video_grid_thw
            torch.testing.assert_close(audio_seqlens, torch.tensor([2]))
            return torch.zeros((3, 1, input_ids.shape[-1]), dtype=torch.long), None

    worker = type("Worker", (), {"processor": Processor()})()
    input_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)
    multi_modal_inputs = {"feature_attention_mask": torch.tensor([[1, 1, 0]], dtype=torch.long)}

    position_ids = AgentLoopWorker._compute_position_ids(
        worker,
        input_ids,
        attention_mask,
        multi_modal_inputs,
    )

    assert position_ids.shape == (1, 4, 3)
    torch.testing.assert_close(position_ids[:, 0], torch.tensor([[0, 1, 2]]))


class _ValidatingProcessor(ProcessorMixin):
    image_token = "<|image_pad|>"
    video_token = "<|video_pad|>"
    audio_token = "<|audio_pad|>"

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.last_text = None

    def __call__(self, *, text, images=None, videos=None, audio=None, **kwargs):
        # Exercise the actual Transformers input contract, including the
        # placeholder-count validation introduced in Transformers 5.24.
        self.validate_inputs(text=text, images=images, videos=videos, audio=audio, **kwargs)
        self.last_text = text
        return BatchFeature({"pixel_values": torch.tensor([1.0])})


def _multimodal_worker(media_tokens_are_special=True):
    control_tokens = ["<unk>", "<pad>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>"]
    media_tokens = ["<|image_pad|>", "<|video_pad|>", "<|audio_pad|>"]
    vocab = {token: index for index, token in enumerate([*control_tokens, *media_tokens, "hello"])}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="<unk>")),
        unk_token="<unk>",
        pad_token="<pad>",
        additional_special_tokens=control_tokens[2:] + (media_tokens if media_tokens_are_special else []),
    )
    return SimpleNamespace(tokenizer=tokenizer, processor=_ValidatingProcessor(tokenizer))


@pytest.mark.parametrize("modality", ["image", "video", "audio"])
@pytest.mark.parametrize("media_tokens_are_special", [True, False])
def test_compute_multimodal_inputs_preserves_media_and_strips_control_tokens(modality, media_tokens_are_special):
    worker = _multimodal_worker(media_tokens_are_special)
    media_token = getattr(worker.processor, f"{modality}_token")
    # Vision placeholders are already expanded; audio has one placeholder here.
    repetitions = 1 if modality == "audio" else 4
    tokens = [
        "<pad>",
        "<|im_start|>",
        "<|vision_start|>",
        *([media_token] * repetitions),
        "<|vision_end|>",
        "hello",
        "<|im_end|>",
        "<pad>",
    ]
    media = {
        "image": {"images": [Image.new("RGB", (8, 8))]},
        "video": {"videos": [[np.zeros((8, 8, 3), dtype=np.uint8)]]},
        "audio": {"audios": [np.zeros(16, dtype=np.float32)]},
    }[modality]
    output = SimpleNamespace(multi_modal_data=media, mm_processor_kwargs={})
    input_ids = torch.tensor([worker.tokenizer.convert_tokens_to_ids(tokens)])

    inputs = AgentLoopWorker._compute_multi_modal_inputs(worker, output, input_ids)

    assert worker.processor.last_text == [f"{media_token} hello"]
    torch.testing.assert_close(inputs["pixel_values"], torch.tensor([1.0]))


def test_compute_multimodal_inputs_preserves_boundaries_between_adjacent_images():
    worker = _multimodal_worker()
    image = Image.new("RGB", (8, 8))
    output = SimpleNamespace(multi_modal_data={"images": [image, image]}, mm_processor_kwargs={})
    image_tokens = ["<|vision_start|>", *("<|image_pad|>" for _ in range(4)), "<|vision_end|>"]
    input_ids = torch.tensor([worker.tokenizer.convert_tokens_to_ids(image_tokens * 2)])

    AgentLoopWorker._compute_multi_modal_inputs(worker, output, input_ids)

    assert worker.processor.last_text == ["<|image_pad|> <|image_pad|>"]
