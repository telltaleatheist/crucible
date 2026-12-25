from __future__ import annotations

import json
import os
import time

__version__ = "0.7.1+fake"

STOP_TEXT = "<|endoftext|>"

STOP_TOKEN = 151643

# Qwen 3.5's ids for its think tags.
THINK_TAGS = {"<think>": 151667, "</think>": 151668}


class _Config:
    def __init__(self) -> None:
        self.model_type = os.environ.get("CRUCIBLE_FAKE_MLX_VLM_MODEL_TYPE", "dots_ocr")
        self.image_token_index = 151665


class _Embedding:
    def __init__(self, inputs_embeds: object) -> None:
        self.inputs_embeds = inputs_embeds

    def to_dict(self) -> dict:
        return {"inputs_embeds": self.inputs_embeds}


def _record(entry: dict) -> None:
    record = os.environ.get("CRUCIBLE_FAKE_MLX_VLM_BATCHES")
    if record:
        with open(record, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")


class FakeModel:
    def __init__(self) -> None:
        self.config = _Config()
        self.language_model = "the language model"

    def get_input_embeddings(self, input_ids: object, pixel_values: object, mask=None, **kwargs):
        cache = kwargs.get("vision_cache")
        if cache is not None:
            key = kwargs["_image_key"]
            _record({"vision_key": key, "cached": cache.get(key) is not None})
            cache.put(key, "features")
        return _Embedding(("embeds", input_ids))


class _Detokenizer:

    def __init__(self) -> None:
        self._codes: list[int] = []
        self.text = ""

    def reset(self) -> None:
        self._codes = []
        self.text = ""

    def add_token(self, token: int) -> None:
        self._codes.append(token)
        if token == ord(" "):  # as the real one: a word is text once the next begins
            self.finalize()

    def finalize(self) -> None:
        self.text = "".join(chr(code) for code in self._codes)


class _Tokenizer:

    def get_vocab(self) -> dict[str, int]:
        if os.environ.get("CRUCIBLE_FAKE_MLX_VLM_MODEL_TYPE") == "qwen3_5":
            return dict(THINK_TAGS)
        return {}

    def decode(self, tokens: list[int]) -> str:
        return "".join(STOP_TEXT if token == STOP_TOKEN else chr(token) for token in tokens)


class _ImageProcessor:

    def __call__(self, images, return_tensors=None):
        grids = []
        for image in images:
            h = max(28, round(image.height / 28) * 28)
            w = max(28, round(image.width / 28) * 28)
            grids.append([1, h // 14, w // 14])
        return {"image_grid_thw": grids}


class FakeProcessor:
    def __init__(self) -> None:
        self.detokenizer = _Detokenizer()
        self.image_processor = _ImageProcessor()
        self.tokenizer = _Tokenizer()


def load(path_or_hf_repo: str, **kwargs):
    delay = os.environ.get("CRUCIBLE_FAKE_MLX_VLM_LOAD_S")
    if delay:
        time.sleep(float(delay))
    return FakeModel(), FakeProcessor()
