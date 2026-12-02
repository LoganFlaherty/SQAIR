"""Condition a compact Transformers journal decoder on scene pixels and geometry."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torch import nn

from src.color_training import MODEL_ID as IMAGE_MODEL_ID
from src.color_training import REVISION as IMAGE_REVISION

MODEL_ID = "google/t5-efficient-tiny"
REVISION = "3441d7e8bf3f89841f366d39452b95200416e4a9"
FEATURE_VERSION = "whole_rgb224_mobilenet_grid4_v1"
IMAGE_EDGE = 224
GRID_EDGE = 4
FEATURE_DIMENSION = 1280


def scene_features(
    encoder, images: list[np.ndarray], *, memory_format=None
) -> torch.Tensor:
    pixels = np.stack(
        [
            np.asarray(
                Image.fromarray(image).resize(
                    (IMAGE_EDGE, IMAGE_EDGE), Image.Resampling.BILINEAR
                ),
                dtype=np.float32,
            ).transpose(2, 0, 1)
            / 127.5
            - 1
            for image in images
        ]
    )
    values = torch.from_numpy(pixels)
    if memory_format == "channels_last":
        values = values.contiguous(memory_format=torch.channels_last)
    elif memory_format == "contiguous":
        values = values.contiguous()
    with torch.inference_mode():
        encoded = encoder(pixel_values=values).last_hidden_state
        return (
            nn.functional.adaptive_avg_pool2d(encoded, (GRID_EDGE, GRID_EDGE))
            .flatten(2)
            .transpose(1, 2)
            .contiguous()
        )


class FusionNetwork(nn.Module):
    def __init__(self, language):
        super().__init__()
        self.language = language
        dimension = language.config.d_model
        self.image_projection = nn.Sequential(
            nn.Linear(FEATURE_DIMENSION, dimension), nn.LayerNorm(dimension)
        )
        self.image_positions = nn.Parameter(
            torch.zeros(1, GRID_EDGE * GRID_EDGE, dimension)
        )

    def encoder_inputs(self, features, input_ids, attention_mask):
        visual = self.image_projection(features) + self.image_positions
        words = self.language.get_input_embeddings()(input_ids)
        visual_mask = torch.ones(
            visual.shape[:2], dtype=attention_mask.dtype, device=attention_mask.device
        )
        return {
            "inputs_embeds": torch.cat((visual, words), dim=1),
            "attention_mask": torch.cat((visual_mask, attention_mask), dim=1),
        }

    def forward(self, features, input_ids, attention_mask, labels):
        return self.language(
            **self.encoder_inputs(features, input_ids, attention_mask),
            labels=labels,
            use_cache=False,
        )


def base_network(
    *, decoder_layers=4, model_id=MODEL_ID, revision=REVISION, pretrained=True
):
    from transformers import AutoConfig, AutoModelForSeq2SeqLM, AutoTokenizer

    from src.captioner import _from_pretrained

    options = {
        "revision": revision,
        "cache_dir": "models/huggingface/hub",
        "local_files_only": not pretrained,
        "trust_remote_code": False,
    }
    tokenizer = _from_pretrained(AutoTokenizer.from_pretrained, model_id, options)
    if pretrained:
        language = _from_pretrained(
            AutoModelForSeq2SeqLM.from_pretrained,
            model_id,
            options,
            dtype=torch.float32,
            use_safetensors=False,
            weights_only=True,
        )
    else:
        config = _from_pretrained(AutoConfig.from_pretrained, model_id, options)
        if (
            type(decoder_layers) is not int
            or not 1 <= decoder_layers <= config.num_decoder_layers
        ):
            raise ValueError("Choose a supported compact journal decoder depth.")
        config.num_decoder_layers = decoder_layers
        language = AutoModelForSeq2SeqLM.from_config(config).float()
    if type(decoder_layers) is not int or not 1 <= decoder_layers <= len(
        language.decoder.block
    ):
        raise ValueError("Choose a supported compact journal decoder depth.")
    language.decoder.block = nn.ModuleList(
        list(language.decoder.block)[:decoder_layers]
    )
    language.config.num_decoder_layers = decoder_layers
    language.decoder.config.num_layers = decoder_layers
    return FusionNetwork(language), tokenizer


def load_image_encoder():
    from transformers import AutoModel

    return (
        AutoModel.from_pretrained(
            IMAGE_MODEL_ID,
            revision=IMAGE_REVISION,
            cache_dir="models/huggingface/hub",
            local_files_only=True,
            trust_remote_code=False,
        )
        .eval()
        .requires_grad_(False)
    )
