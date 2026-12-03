import json
from pathlib import Path
from typing import Any


def ensure_dir(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)
    return path


def as_plain_dict(cfg: Any):
    try:
        from omegaconf import OmegaConf

        return OmegaConf.to_container(cfg, resolve=True)
    except Exception:
        if isinstance(cfg, dict):
            return {k: as_plain_dict(v) for k, v in cfg.items()}
        return cfg


def save_json(data: Any, path: str):
    ensure_dir(str(Path(path).parent))
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
