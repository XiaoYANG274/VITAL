import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import decord
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset


@dataclass
class ActivityNetQASample:
    video_tensor: torch.Tensor
    frames_for_vlm: List[Image.Image]
    fps: float
    question: str
    answer: str
    question_type: int
    sample_id: str
    metadata: Dict[str, Any]


def uniform_frame_indices(num_frames: int, count: int) -> np.ndarray:
    if num_frames <= 0:
        raise ValueError("Cannot sample an empty video")
    if count <= 0:
        raise ValueError("Frame count must be positive")
    return np.rint(np.linspace(0, num_frames - 1, count)).astype(np.int64)


def sampled_frame_rate(source_fps: float, source_frames: int, sampled_frames: int) -> float:
    if source_fps <= 0 or source_frames <= 1 or sampled_frames <= 1:
        return 1.0
    return float(sampled_frames - 1) * float(source_fps) / float(source_frames - 1)


def _read_manifest(path: str) -> List[Dict[str, Any]]:
    manifest_path = Path(path)
    if manifest_path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    return payload["samples"] if isinstance(payload, dict) and "samples" in payload else payload


def _decode_frames(reader: decord.VideoReader, indices: np.ndarray) -> np.ndarray:
    try:
        return reader.get_batch(indices).asnumpy()
    except decord.DECORDError:
        return np.stack([reader[int(index)].asnumpy() for index in indices])


class ActivityNetQADataset(Dataset):
    """ActivityNet-QA videos decoded into separate Qwen and physiology views."""

    def __init__(self, manifest: str, video_frames: int = 16, phys_frames: int = 160, phys_image_size: int = 72):
        self.manifest = str(manifest)
        self.items = _read_manifest(self.manifest)
        self.video_frames = int(video_frames)
        self.phys_frames = int(phys_frames)
        self.phys_image_size = int(phys_image_size)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int) -> ActivityNetQASample:
        item = self.items[idx]
        video_path = Path(item["video_path"])
        if not video_path.is_file():
            raise FileNotFoundError(video_path)
        reader = decord.VideoReader(str(video_path), ctx=decord.cpu(0), num_threads=2)
        num_frames = len(reader)
        if num_frames == 0:
            raise ValueError(f"Empty video: {video_path}")
        source_fps = float(reader.get_avg_fps() or 1.0)
        vlm_indices = uniform_frame_indices(num_frames, self.video_frames)
        vlm_array = _decode_frames(reader, vlm_indices)
        phys_array = _decode_frames(reader, uniform_frame_indices(num_frames, self.phys_frames))
        frames_for_vlm = [Image.fromarray(frame.astype("uint8"), mode="RGB") for frame in vlm_array]
        phys = torch.from_numpy(phys_array).float().permute(0, 3, 1, 2)
        phys = F.interpolate(phys, size=(self.phys_image_size, self.phys_image_size), mode="bilinear", align_corners=False)
        video_tensor = phys.permute(1, 0, 2, 3).contiguous() / 255.0
        return ActivityNetQASample(
            video_tensor=video_tensor,
            frames_for_vlm=frames_for_vlm,
            fps=sampled_frame_rate(source_fps, num_frames, len(vlm_indices)),
            question=str(item["question"]),
            answer=str(item["answer"]),
            question_type=int(item.get("question_type", item.get("type", -1))),
            sample_id=str(item["question_id"]),
            metadata=item,
        )
