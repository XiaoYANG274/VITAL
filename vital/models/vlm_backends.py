from __future__ import annotations

from dataclasses import dataclass

import torch
from peft import PeftModel
from transformers import (
    AutoConfig,
    AutoModel,
    AutoProcessor,
    LlavaNextVideoForConditionalGeneration,
    PreTrainedModel,
    Qwen3VLForConditionalGeneration,
)


def _accelerate_unwrap(model):
    return model.module if hasattr(model, "module") else model


def base_vlm_model(model):
    model = _accelerate_unwrap(model)
    return model.get_base_model() if isinstance(model, PeftModel) else model


def hidden_size_from_config(config) -> int:
    """Resolve the language hidden size across supported multimodal configs."""
    for name in ("text_config", "llm_config", "language_config"):
        nested = getattr(config, name, None)
        if nested is not None and getattr(nested, "hidden_size", None) is not None:
            return int(nested.hidden_size)
    if getattr(config, "hidden_size", None) is not None:
        return int(config.hidden_size)
    raise ValueError(f"Could not resolve language hidden_size from {type(config).__name__}")


def resolve_model_path(model_cfg) -> str:
    path = str(getattr(model_cfg, "path", "") or getattr(model_cfg, "qwen_path", ""))
    if not path:
        raise ValueError("model.path (or legacy model.qwen_path) must be configured")
    return path


def resolve_model_hidden_size(model_cfg) -> int:
    path = resolve_model_path(model_cfg)
    config = AutoConfig.from_pretrained(path, trust_remote_code=True)
    discovered = hidden_size_from_config(config)
    configured = getattr(model_cfg, "llm_dim", "auto")
    if configured not in (None, "", "auto") and int(configured) != discovered:
        raise ValueError(
            f"Configured model.llm_dim={configured} does not match {path} hidden_size={discovered}"
        )
    return discovered


@dataclass(frozen=True)
class BackendModelInputs:
    inputs_embeds: torch.Tensor
    attention_mask: torch.Tensor
    extra_kwargs: dict


class VLMBackend:
    family = ""

    def load_processor(self, path: str):
        """Load the exact processor used by training without instantiating model weights."""
        return AutoProcessor.from_pretrained(path, trust_remote_code=True)

    def load(self, path: str, dtype):
        processor = self.load_processor(path)
        model = self._load_model(path, dtype)
        return processor, model

    def _load_model(self, path: str, dtype):
        raise NotImplementedError

    def hidden_size(self, model) -> int:
        return hidden_size_from_config(base_vlm_model(model).config)

    def prepare_tokenizer(self, processor, model):
        return None

    def resize_token_embeddings(self, model, size: int):
        base_vlm_model(model).resize_token_embeddings(size)

    def prepare_inputs(self, model, inputs, phys_embeds, injector) -> BackendModelInputs:
        base = base_vlm_model(model)
        embeds = base.get_input_embeddings()(inputs["input_ids"]).clone()
        embeds = injector.inject_into_embeddings(inputs["input_ids"], embeds, phys_embeds)
        return BackendModelInputs(embeds, inputs["attention_mask"], self._visual_kwargs(inputs))

    def _visual_kwargs(self, inputs):
        return {}

    def forward(self, model, prepared: BackendModelInputs, labels):
        return model(
            input_ids=None,
            inputs_embeds=prepared.inputs_embeds,
            attention_mask=prepared.attention_mask,
            labels=labels,
            **prepared.extra_kwargs,
        )

    def generate(self, model, prepared: BackendModelInputs, max_new_tokens: int = 16):
        return model.generate(
            input_ids=None,
            inputs_embeds=prepared.inputs_embeds,
            attention_mask=prepared.attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            **prepared.extra_kwargs,
        )

    def lora_exclude_modules(self):
        return None

    def enable_input_require_grads(self, model):
        model.enable_input_require_grads()

    def enable_gradient_checkpointing(self, model):
        model.gradient_checkpointing_enable()


class Qwen3VLBackend(VLMBackend):
    family = "qwen3_vl"

    def _load_model(self, path: str, dtype):
        return Qwen3VLForConditionalGeneration.from_pretrained(
            path, torch_dtype=dtype, device_map=None, trust_remote_code=True
        )

    def _visual_kwargs(self, inputs):
        keys = ("pixel_values_videos", "video_grid_thw", "second_per_grid_ts")
        return {key: inputs[key] for key in keys if key in inputs}

    def lora_exclude_modules(self):
        return r".*visual.*"


class LlavaNextVideoBackend(VLMBackend):
    family = "llava_next_video"

    def _load_model(self, path: str, dtype):
        return LlavaNextVideoForConditionalGeneration.from_pretrained(
            path, torch_dtype=dtype, device_map=None
        )

    def _visual_kwargs(self, inputs):
        keys = ("pixel_values_videos", "pixel_values", "image_sizes")
        return {key: inputs[key] for key in keys if key in inputs}

    def lora_exclude_modules(self):
        return r".*(?:vision_tower|multi_modal_projector|vision_resampler).*"


class MiniCPMV4Backend(VLMBackend):
    family = "minicpm_v4"

    def _load_model(self, path: str, dtype):
        # MiniCPM-V-4 remote code predates the Transformers 5 tied-weight API.
        needs_tied_weight_shim = not hasattr(PreTrainedModel, "all_tied_weights_keys")
        if needs_tied_weight_shim:
            PreTrainedModel.all_tied_weights_keys = {}
        try:
            model = AutoModel.from_pretrained(
                path, torch_dtype=dtype, device_map=None, trust_remote_code=True
            )
            if needs_tied_weight_shim:
                model.all_tied_weights_keys = {}
            return model
        finally:
            if needs_tied_weight_shim:
                del PreTrainedModel.all_tied_weights_keys

    def prepare_tokenizer(self, processor, model):
        tokenizer = processor.tokenizer
        image_tokens = ["<image>", "</image>", "<slice>", "</slice>"]
        special_tokens = list(
            getattr(tokenizer, "additional_special_tokens", None)
            or getattr(tokenizer, "extra_special_tokens", None)
            or []
        )
        special_tokens.extend(token for token in image_tokens if token not in special_tokens)
        added = tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})
        if added > 0:
            self.resize_token_embeddings(model, len(tokenizer))

    def resize_token_embeddings(self, model, size: int):
        base_vlm_model(model).llm.resize_token_embeddings(size)

    def prepare_inputs(self, model, inputs, phys_embeds, injector) -> BackendModelInputs:
        base = base_vlm_model(model)
        data = {
            key: inputs[key]
            for key in ("input_ids", "pixel_values", "image_bound", "tgt_sizes", "position_ids")
            if key in inputs
        }
        embeds, _ = base.get_vllm_embedding(data)
        embeds = injector.inject_into_embeddings(inputs["input_ids"], embeds, phys_embeds)
        extra = {}
        if "position_ids" in inputs:
            extra["position_ids"] = inputs["position_ids"].long()
        return BackendModelInputs(embeds, inputs["attention_mask"], extra)

    def forward(self, model, prepared: BackendModelInputs, labels):
        base = base_vlm_model(model)
        return base.llm(
            input_ids=None,
            inputs_embeds=prepared.inputs_embeds,
            attention_mask=prepared.attention_mask,
            labels=labels,
            **prepared.extra_kwargs,
        )

    def generate(self, model, prepared: BackendModelInputs, max_new_tokens: int = 16):
        base = base_vlm_model(model)
        return base.llm.generate(
            inputs_embeds=prepared.inputs_embeds,
            attention_mask=prepared.attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            **prepared.extra_kwargs,
        )

    def lora_exclude_modules(self):
        return r".*(?:vpm|resampler).*"

    def enable_input_require_grads(self, model):
        base_vlm_model(model).llm.enable_input_require_grads()

    def enable_gradient_checkpointing(self, model):
        base_vlm_model(model).llm.gradient_checkpointing_enable()


_BACKENDS = {
    backend.family: backend
    for backend in (Qwen3VLBackend(), LlavaNextVideoBackend(), MiniCPMV4Backend())
}


def register_vlm_backend(backend: VLMBackend, replace: bool = False) -> None:
    family = str(backend.family).strip().lower().replace("-", "_")
    if not family:
        raise ValueError("A backend must define a non-empty family name")
    if family in _BACKENDS and not replace:
        raise ValueError(f"Backend {family!r} is already registered")
    _BACKENDS[family] = backend


def get_vlm_backend(family: str) -> VLMBackend:
    normalized = str(family).strip().lower().replace("-", "_")
    aliases = {
        "qwen": "qwen3_vl",
        "qwen3vl": "qwen3_vl",
        "minicpm": "minicpm_v4",
        "minicpm_v": "minicpm_v4",
        "llava": "llava_next_video",
        "llava_next": "llava_next_video",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in _BACKENDS:
        raise ValueError(f"Unsupported model.family={family!r}; expected one of {sorted(_BACKENDS)}")
    return _BACKENDS[normalized]
