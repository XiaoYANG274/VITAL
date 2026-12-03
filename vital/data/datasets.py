import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

try:
    from qwen_vl_utils import process_vision_info
except ImportError:
    process_vision_info = None


@dataclass
class RPPGSample:
    video_tensor: torch.Tensor
    frames_for_vlm: List[Image.Image]
    gt_hr: float
    gt_ppg: Optional[torch.Tensor]
    domain: str
    domain_id: int
    sample_id: str
    metadata: Dict[str, Any]


def format_hr_target(hr: float) -> str:
    """Canonical assistant target formatting used by VLM training."""
    return f"{float(hr):.1f}"


def _load_json(path: str):
    with open(path, "r") as f:
        return json.load(f)


def _load_video_tensor(path: str, max_frames: int) -> torch.Tensor:
    data = torch.load(path, map_location="cpu")
    frames = data if isinstance(data, torch.Tensor) else data.get("frames")
    if frames is None:
        raise ValueError(f"No frames tensor found in {path}")
    frames = frames[:max_frames]
    if frames.ndim != 4:
        raise ValueError(f"Expected [T,H,W,C] video tensor, got {tuple(frames.shape)} from {path}")
    return frames


def _resize_video(frames: torch.Tensor, size: int) -> torch.Tensor:
    frames = frames.float().permute(0, 3, 1, 2)
    if frames.shape[-2:] != (size, size):
        frames = F.interpolate(frames, size=(size, size), mode="bilinear", align_corners=False)
    return frames.permute(1, 0, 2, 3) / 255.0


def _frames_to_pil(frames: torch.Tensor, max_frames: int) -> List[Image.Image]:
    return [Image.fromarray(frames[i].numpy().astype("uint8")) for i in range(min(max_frames, frames.shape[0]))]


def uniform_sample_frames(frames: List[Image.Image], num_frames: int) -> List[Image.Image]:
    """Uniformly sample an exact visual-frame budget while retaining both endpoints."""
    if num_frames <= 0 or len(frames) <= num_frames:
        return list(frames)
    indices = torch.linspace(0, len(frames) - 1, steps=num_frames).round().long().tolist()
    return [frames[index] for index in indices]


class RPPGDataset(Dataset):
    """Unified dataset for DL, projector pretraining, Qwen SFT, and evaluation."""

    def __init__(
        self,
        dataset_info: str,
        domain: Optional[str] = None,
        domain_id: int = 0,
        max_frames: int = 160,
        image_size: int = 72,
        require_ppg: bool = False,
        filter_missing: bool = False,
        min_hr: Optional[float] = None,
        max_hr: Optional[float] = None,
    ):
        self.dataset_info = str(dataset_info)
        self.items = _load_json(self.dataset_info)
        if filter_missing:
            kept = []
            for item in self.items:
                video_path = item.get("video_pt_path") or item.get("video_path")
                label_path = item.get("label_json_path") or item.get("label_path")
                if not video_path or not Path(video_path).exists():
                    continue
                if label_path and not Path(label_path).exists():
                    continue
                label = item
                if label_path:
                    try:
                        label = {**item, **_load_json(label_path)}
                    except Exception:
                        continue
                try:
                    hr = float(label.get("hr"))
                except (TypeError, ValueError):
                    continue
                if hr != hr:
                    continue
                if min_hr is not None and hr < float(min_hr):
                    continue
                if max_hr is not None and hr > float(max_hr):
                    continue
                kept.append(item)
            self.items = kept
        self.domain = domain or Path(dataset_info).parent.name.replace("_processed", "")
        self.domain_id = int(domain_id)
        self.max_frames = int(max_frames)
        self.image_size = int(image_size)
        self.require_ppg = bool(require_ppg)

    def __len__(self):
        return len(self.items)

    @staticmethod
    def _label_for_item(item: Dict[str, Any]) -> Dict[str, Any]:
        label = item
        label_path = item.get("label_json_path") or item.get("label_path")
        if label_path:
            label = {**item, **_load_json(label_path)}
        return label

    def get_target_record(self, idx: int) -> Dict[str, Any]:
        """Return the training target metadata without loading video tensors."""
        item = self.items[idx]
        label = self._label_for_item(item)
        if "hr" not in label:
            raise ValueError(f"Missing HR label for item {idx} in {self.dataset_info}")
        return {
            "gt_hr": float(label["hr"]),
            "domain": self.domain,
            "domain_id": self.domain_id,
            "sample_id": str(item.get("sample_id") or item.get("subject") or item.get("video_path") or idx),
            "source_index": int(idx),
        }

    def __getitem__(self, idx: int) -> RPPGSample:
        item = self.items[idx]
        video_path = item.get("video_pt_path") or item.get("video_path")
        if not video_path:
            raise ValueError(f"Missing video path for item {idx} in {self.dataset_info}")

        raw_frames = _load_video_tensor(video_path, self.max_frames)
        video_tensor = _resize_video(raw_frames, self.image_size)
        frames_for_vlm = _frames_to_pil(raw_frames, self.max_frames)

        label = self._label_for_item(item)
        if "hr" not in label:
            raise ValueError(f"Missing HR label for item {idx} in {self.dataset_info}")
        gt_hr = float(label["hr"])

        ppg = label.get("ppg")
        gt_ppg = None
        if ppg is not None:
            gt_ppg = torch.tensor(ppg[: self.max_frames - 1], dtype=torch.float32)
        elif self.require_ppg:
            raise ValueError(f"Missing PPG label for item {idx} in {self.dataset_info}")

        sample_id = str(item.get("sample_id") or item.get("subject") or item.get("video_path") or video_path)
        return RPPGSample(
            video_tensor=video_tensor,
            frames_for_vlm=frames_for_vlm,
            gt_hr=gt_hr,
            gt_ppg=gt_ppg,
            domain=self.domain,
            domain_id=self.domain_id,
            sample_id=sample_id,
            metadata=item,
        )


class MultiSourceRPPGDataset(Dataset):
    def __init__(
        self,
        sources: List[Dict[str, Any]],
        max_frames: int = 160,
        image_size: int = 72,
        require_ppg: bool = False,
        filter_missing: bool = False,
    ):
        self.datasets = [
            RPPGDataset(
                source["dataset_info"],
                domain=source.get("domain"),
                domain_id=source.get("domain_id", idx),
                max_frames=max_frames,
                image_size=image_size,
                require_ppg=require_ppg,
                filter_missing=bool(source.get("filter_missing", filter_missing)),
            )
            for idx, source in enumerate(sources)
        ]
        self.cumulative = []
        total = 0
        for dataset in self.datasets:
            total += len(dataset)
            self.cumulative.append(total)
        self.domain_ids = [
            dataset.domain_id
            for dataset in self.datasets
            for _ in range(len(dataset))
        ]

    def __len__(self):
        return self.cumulative[-1] if self.cumulative else 0

    def get_target_record(self, idx: int) -> Dict[str, Any]:
        if idx < 0:
            idx += len(self)
        if idx < 0 or idx >= len(self):
            raise IndexError(idx)
        prev = 0
        for dataset, end in zip(self.datasets, self.cumulative):
            if idx < end:
                record = dataset.get_target_record(idx - prev)
                record["global_index"] = int(idx)
                return record
            prev = end
        raise IndexError(idx)

    def __getitem__(self, idx: int) -> RPPGSample:
        if idx < 0:
            idx += len(self)
        if idx < 0 or idx >= len(self):
            raise IndexError(idx)
        prev = 0
        for dataset, end in zip(self.datasets, self.cumulative):
            if idx < end:
                return dataset[idx - prev]
            prev = end
        raise IndexError(idx)


def collate_phys_batch(batch: List[RPPGSample]) -> Dict[str, Any]:
    out = {
        "video_tensor": torch.stack([row.video_tensor for row in batch]),
        "gt_hr": torch.tensor([row.gt_hr for row in batch], dtype=torch.float32),
        "domain_id": torch.tensor([row.domain_id for row in batch], dtype=torch.long),
        "domain": [row.domain for row in batch],
        "sample_id": [row.sample_id for row in batch],
        "metadata": [row.metadata for row in batch],
    }
    if all(row.gt_ppg is not None for row in batch):
        out["gt_ppg"] = torch.stack([row.gt_ppg for row in batch])
    return out


def collate_qwen_batch(batch: List[RPPGSample], processor, prompt: str, phys_token: str, num_phys_tokens: int, add_answer: bool = True):
    phys_placeholder = " ".join([phys_token] * int(num_phys_tokens))
    messages_list = []
    for row in batch:
        msg = [{"role": "user", "content": [
            {"type": "video", "video": row.frames_for_vlm, "fps": 8.0},
            {"type": "text", "text": phys_placeholder + "\n" + prompt},
        ]}]
        if add_answer:
            msg.append({"role": "assistant", "content": f"{row.gt_hr:.1f}"})
        messages_list.append(msg)

    texts = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=not add_answer) for m in messages_list]
    if process_vision_info is not None:
        try:
            results = [process_vision_info(m, return_video_kwargs=True) for m in messages_list]
            video_inputs = [row[1] for row in results]
        except TypeError:
            results = [process_vision_info(m) for m in messages_list]
            video_inputs = [row[1] for row in results]
    else:
        video_inputs = [row.frames_for_vlm for row in batch]
    video_metadata = [
        {
            "total_num_frames": len(row.frames_for_vlm),
            "fps": 30.0,
            "frames_indices": list(range(len(row.frames_for_vlm))),
        }
        for row in batch
    ]
    inputs = processor(
        text=texts,
        videos=video_inputs,
        fps=8.0,
        video_metadata=video_metadata,
        padding=True,
        return_tensors="pt",
    )
    label_ids = processor.tokenizer([f"{row.gt_hr:.1f}" for row in batch], return_tensors="pt", padding=True)["input_ids"]
    phys = collate_phys_batch(batch)
    phys["processor_inputs"] = inputs
    phys["label_ids"] = label_ids
    return phys


def collate_native_qwen_batch(
    batch: List[RPPGSample],
    processor,
    prompt: str,
    fps: float = 30.0,
    add_answer: bool = True,
):
    messages_list = []
    for row in batch:
        messages = [{"role": "user", "content": [
            {"type": "video", "video": row.frames_for_vlm, "fps": float(fps)},
            {"type": "text", "text": prompt},
        ]}]
        if add_answer:
            messages.append({"role": "assistant", "content": f"{row.gt_hr:.1f}"})
        messages_list.append(messages)

    texts = [
        processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=not add_answer)
        for messages in messages_list
    ]
    if process_vision_info is not None:
        try:
            results = [process_vision_info(messages, return_video_kwargs=True) for messages in messages_list]
            video_inputs = [result[1] for result in results]
        except TypeError:
            results = [process_vision_info(messages) for messages in messages_list]
            video_inputs = [result[1] for result in results]
    else:
        video_inputs = [row.frames_for_vlm for row in batch]

    video_metadata = [
        {
            "total_num_frames": len(row.frames_for_vlm),
            "fps": float(fps),
            "frames_indices": list(range(len(row.frames_for_vlm))),
        }
        for row in batch
    ]
    inputs = processor(
        text=texts,
        videos=video_inputs,
        video_metadata=video_metadata,
        padding=True,
        return_tensors="pt",
    )
    encoded_answers = processor.tokenizer(
        [f"{row.gt_hr:.1f}" for row in batch],
        add_special_tokens=False,
        padding=False,
    )["input_ids"]
    max_answer_len = max(len(token_ids) for token_ids in encoded_answers)
    label_ids = torch.full(
        (len(encoded_answers), max_answer_len),
        processor.tokenizer.pad_token_id,
        dtype=torch.long,
    )
    for row_idx, token_ids in enumerate(encoded_answers):
        label_ids[row_idx, : len(token_ids)] = torch.tensor(token_ids, dtype=torch.long)
    out = collate_phys_batch(batch)
    out["processor_inputs"] = inputs
    out["label_ids"] = label_ids
    return out


def collate_phys_text_batch(
    batch: List[RPPGSample],
    processor,
    prompt: str,
    phys_token: str,
    num_phys_tokens: int,
    add_answer: bool = True,
):
    phys_placeholder = " ".join([phys_token] * int(num_phys_tokens))
    messages_list = []
    for row in batch:
        msg = [{"role": "user", "content": phys_placeholder + "\n" + prompt}]
        if add_answer:
            msg.append({"role": "assistant", "content": f"{row.gt_hr:.1f}"})
        messages_list.append(msg)

    texts = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=not add_answer) for m in messages_list]
    inputs = processor(text=texts, padding=True, return_tensors="pt")
    label_ids = processor.tokenizer([f"{row.gt_hr:.1f}" for row in batch], return_tensors="pt", padding=True)["input_ids"]
    phys = collate_phys_batch(batch)
    phys["processor_inputs"] = inputs
    phys["label_ids"] = label_ids
    return phys


def _encode_answer_labels(processor, batch):
    tokenizer = processor.tokenizer
    encoded = tokenizer(
        [format_hr_target(row.gt_hr) for row in batch],
        add_special_tokens=False,
        padding=True,
        return_tensors="pt",
    )
    return encoded["input_ids"]


def _encode_contextual_answer_labels(tokenizer, prompt_texts, batch):
    encoded_answers = []
    for prompt_text, row in zip(prompt_texts, batch):
        answer = f"{row.gt_hr:.1f}"
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        context_ids = tokenizer(prompt_text + answer, add_special_tokens=False)["input_ids"]

        common_prefix_len = 0
        for prompt_id, context_id in zip(prompt_ids, context_ids):
            if prompt_id != context_id:
                break
            common_prefix_len += 1

        answer_ids = context_ids[common_prefix_len:]
        if not answer_ids:
            raise ValueError(f"MiniCPM tokenizer produced no answer tokens for {answer!r}")
        encoded_answers.append(answer_ids)

    pad_token_id = tokenizer.pad_token_id
    label_ids = torch.full(
        (len(encoded_answers), max(map(len, encoded_answers))),
        pad_token_id,
        dtype=torch.long,
    )
    for row_idx, answer_ids in enumerate(encoded_answers):
        label_ids[row_idx, : len(answer_ids)] = torch.tensor(answer_ids, dtype=torch.long)
    return label_ids


def _phys_prompt(prompt: str, phys_token: str, num_phys_tokens: int) -> str:
    return " ".join([phys_token] * int(num_phys_tokens)) + "\n" + prompt


def _collate_qwen_family(
    batch,
    processor,
    prompt,
    phys_token,
    num_phys_tokens,
    add_answer,
    use_video,
    num_video_frames,
    return_debug=False,
):
    prompt_text = _phys_prompt(prompt, phys_token, num_phys_tokens)
    messages_list = []
    videos = []
    for row in batch:
        content = []
        if use_video:
            sampled = uniform_sample_frames(row.frames_for_vlm, num_video_frames)
            videos.append(sampled)
            content.append({"type": "video", "video": sampled})
        content.append({"type": "text", "text": prompt_text})
        messages = [{"role": "user", "content": content}]
        if add_answer:
            messages.append({"role": "assistant", "content": format_hr_target(row.gt_hr)})
        messages_list.append(messages)

    texts = [
        processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=not add_answer)
        for messages in messages_list
    ]
    kwargs = {"text": texts, "padding": True, "return_tensors": "pt"}
    if use_video:
        video_metadata = [
            {
                "total_num_frames": len(video),
                "fps": len(video) / (160.0 / 30.0),
                "frames_indices": list(range(len(video))),
            }
            for video in videos
        ]
        kwargs.update({"videos": videos, "video_metadata": video_metadata, "do_sample_frames": False})
    inputs = processor(**kwargs)
    out = collate_phys_batch(batch)
    out["processor_inputs"] = inputs
    out["label_ids"] = _encode_answer_labels(processor, batch)
    out["vlm_frame_count"] = [len(video) for video in videos] if use_video else [0] * len(batch)
    if return_debug:
        out["rendered_texts"] = texts
        out["target_responses"] = [format_hr_target(row.gt_hr) for row in batch]
        out["messages"] = messages_list
    return out


def _collate_llava_next_video(
    batch,
    processor,
    prompt,
    phys_token,
    num_phys_tokens,
    add_answer,
    use_video,
    num_video_frames,
    return_debug=False,
):
    prompt_text = _phys_prompt(prompt, phys_token, num_phys_tokens)
    texts = []
    videos = []
    for row in batch:
        video_prefix = "<video>\n" if use_video else ""
        answer = format_hr_target(row.gt_hr) if add_answer else ""
        texts.append(f"USER: {video_prefix}{prompt_text} ASSISTANT: {answer}")
        if use_video:
            videos.append(uniform_sample_frames(row.frames_for_vlm, num_video_frames))

    kwargs = {"text": texts, "padding": True, "return_tensors": "pt"}
    if use_video:
        kwargs.update({"videos": videos, "do_sample_frames": False})
    inputs = processor(**kwargs)
    out = collate_phys_batch(batch)
    out["processor_inputs"] = inputs
    out["label_ids"] = _encode_answer_labels(processor, batch)
    out["vlm_frame_count"] = [len(video) for video in videos] if use_video else [0] * len(batch)
    if return_debug:
        out["rendered_texts"] = texts
        out["target_responses"] = [format_hr_target(row.gt_hr) for row in batch]
        out["messages"] = None
    return out


def _collate_minicpm_v4(
    batch,
    processor,
    prompt,
    phys_token,
    num_phys_tokens,
    add_answer,
    use_video,
    num_video_frames,
    return_debug=False,
):
    prompt_text = _phys_prompt(prompt, phys_token, num_phys_tokens)
    texts = []
    generation_prompts = []
    image_batches = []
    for row in batch:
        frames = uniform_sample_frames(row.frames_for_vlm, num_video_frames) if use_video else []
        image_batches.append(frames)
        image_markers = "\n".join(["(<image>./</image>)"] * len(frames))
        user_text = f"{image_markers}\n{prompt_text}" if image_markers else prompt_text
        user_messages = [{"role": "user", "content": user_text}]
        generation_prompt = processor.tokenizer.apply_chat_template(
            user_messages, tokenize=False, add_generation_prompt=True
        )
        generation_prompts.append(generation_prompt)
        messages = list(user_messages)
        if add_answer:
            messages.append({"role": "assistant", "content": f"{row.gt_hr:.1f}"})
        texts.append(
            processor.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=not add_answer
            )
        )

    inputs = processor(
        texts,
        image_batches,
        max_slice_nums=1,
        use_image_id=False,
        return_tensors="pt",
        padding=True,
    )
    out = collate_phys_batch(batch)
    out["processor_inputs"] = inputs
    out["label_ids"] = (
        _encode_contextual_answer_labels(processor.tokenizer, generation_prompts, batch)
        if add_answer
        else _encode_answer_labels(processor, batch)
    )
    out["vlm_frame_count"] = [len(frames) for frames in image_batches]
    if return_debug:
        out["rendered_texts"] = texts
        out["target_responses"] = [format_hr_target(row.gt_hr) for row in batch]
        out["messages"] = None
    return out


def collate_vlm_batch(
    batch: List[RPPGSample],
    processor,
    family: str,
    prompt: str,
    phys_token: str,
    num_phys_tokens: int,
    add_answer: bool = True,
    use_video: bool = True,
    num_video_frames: int = 32,
    return_debug: bool = False,
):
    family = str(family).lower().replace("-", "_")
    if family in {"qwen", "qwen3vl", "qwen3_vl"}:
        collator = _collate_qwen_family
    elif family in {"llava", "llava_next", "llava_next_video"}:
        collator = _collate_llava_next_video
    elif family in {"minicpm", "minicpm_v", "minicpm_v4"}:
        collator = _collate_minicpm_v4
    else:
        raise ValueError(f"Unsupported VLM family for collation: {family}")
    return collator(
        batch,
        processor,
        prompt,
        phys_token,
        num_phys_tokens,
        add_answer,
        use_video,
        num_video_frames,
        return_debug,
    )
