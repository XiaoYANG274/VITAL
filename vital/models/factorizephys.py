"""Adapter for the external FactorizePhys implementation in rPPG-Toolbox."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn


PINNED_RPPG_TOOLBOX_COMMIT = "b7500b848f84ad7f86e277b4612563b69f4f88f9"


def resolve_toolbox_root(configured_path: str | None = None) -> Path:
    value = configured_path or os.environ.get("FACTORIZYPHYS_ROOT", "")
    if not value:
        raise FileNotFoundError(
            "FactorizePhys is an external dependency. Set FACTORIZYPHYS_ROOT to an "
            "rPPG-Toolbox checkout; see README.md for the pinned revision."
        )
    root = Path(value).expanduser().resolve()
    expected = root / "neural_methods" / "model" / "FactorizePhys" / "FactorizePhys.py"
    if not expected.is_file():
        raise FileNotFoundError(f"Invalid FACTORIZYPHYS_ROOT={root}: missing {expected}")
    return root


def load_factorizephys(toolbox_root: str | None = None):
    root = resolve_toolbox_root(toolbox_root)
    root_text = str(root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    module = importlib.import_module("neural_methods.model.FactorizePhys.FactorizePhys")
    return module.FactorizePhys, dict(module.model_config)


def clean_state_dict(state):
    if isinstance(state, dict):
        state = state.get("state_dict", state.get("model_state_dict", state))
    return {key[7:] if key.startswith("module.") else key: value for key, value in state.items()}


def load_encoder_weights(model: nn.Module, checkpoint: str, map_location="cpu", strict: bool = False):
    state = clean_state_dict(torch.load(checkpoint, map_location=map_location, weights_only=False))
    return model.load_state_dict(state, strict=strict)


class FactorizePhysBackbone(nn.Module):
    def __init__(
        self,
        frames: int = 160,
        in_channels: int = 3,
        dropout: float = 0.1,
        use_fsam: bool = False,
        residual: bool = True,
        inference: bool = True,
        device=None,
        toolbox_root: str | None = None,
    ):
        super().__init__()
        factorizephys, defaults = load_factorizephys(toolbox_root)
        defaults.update(
            {
                "MD_FSAM": bool(use_fsam),
                "MD_RESIDUAL": bool(residual),
                "MD_INFERENCE": bool(inference),
                "frames": int(frames),
            }
        )
        self.model = factorizephys(
            frames=int(frames),
            md_config=defaults,
            in_channels=int(in_channels),
            dropout=float(dropout),
            device=device or torch.device("cpu"),
        )

    @property
    def norm(self):
        return self.model.norm

    @property
    def feature_extractor(self):
        return self.model.rppg_feature_extractor

    def forward(self, video):
        return self.model(video)
