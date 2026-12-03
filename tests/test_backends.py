from types import SimpleNamespace

import torch

from vital.models.projector import _pool_temporal_tokens
from vital.models.vlm_backends import VLMBackend, get_vlm_backend, hidden_size_from_config, register_vlm_backend


def test_backend_registry():
    assert get_vlm_backend("qwen").family == "qwen3_vl"
    assert get_vlm_backend("llava").family == "llava_next_video"
    assert get_vlm_backend("MiniCPM-V").family == "minicpm_v4"



def test_backend_extension_registry():
    class DemoBackend(VLMBackend):
        family = "demo_test"

    register_vlm_backend(DemoBackend(), replace=True)
    assert get_vlm_backend("demo_test").family == "demo_test"


def test_hidden_size_is_discovered_from_nested_config():
    config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=4096))
    assert hidden_size_from_config(config) == 4096


def test_projector_token_pool_supports_model_independent_token_budget():
    inputs = torch.randn(2, 17, 32)
    outputs = _pool_temporal_tokens(inputs, 9)
    assert outputs.shape == (2, 9, 32)
