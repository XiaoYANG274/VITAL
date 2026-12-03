from __future__ import annotations

from typing import List

import torch

from .activitynet_qa import ActivityNetQASample
from .datasets import uniform_sample_frames


def _pad_ids(rows, pad_token_id):
    width = max(map(len, rows))
    result = torch.full((len(rows), width), int(pad_token_id), dtype=torch.long)
    for index, values in enumerate(rows):
        result[index, : len(values)] = torch.tensor(values, dtype=torch.long)
    return result


def _answer_ids(tokenizer, answers):
    rows = tokenizer(answers, add_special_tokens=False, padding=False)["input_ids"]
    return _pad_ids(rows, tokenizer.pad_token_id)


def _contextual_answer_ids(tokenizer, prompts, answers):
    rows = []
    for prompt, answer in zip(prompts, answers):
        prefix = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        combined = tokenizer(prompt + answer, add_special_tokens=False)["input_ids"]
        common = 0
        for left, right in zip(prefix, combined):
            if left != right:
                break
            common += 1
        answer_ids = combined[common:]
        if not answer_ids:
            raise ValueError(f"Tokenizer produced no contextual answer tokens for {answer!r}")
        rows.append(answer_ids)
    return _pad_ids(rows, tokenizer.pad_token_id)


def collate_video_qa_batch(
    batch: List[ActivityNetQASample],
    processor,
    family: str,
    prompt_template: str,
    phys_token: str,
    num_phys_tokens: int,
    num_video_frames: int,
    add_answer: bool = True,
):
    family = str(family).lower().replace("-", "_")
    placeholder = " ".join([phys_token] * int(num_phys_tokens))
    prompts = [f"{placeholder}\n{prompt_template.format(question=row.question)}" for row in batch]
    answers = [row.answer for row in batch]
    videos = [
        uniform_sample_frames(row.frames_for_vlm, int(num_video_frames))
        for row in batch
    ]

    if family in {"qwen", "qwen3vl", "qwen3_vl"}:
        messages_list = []
        for prompt, answer, video in zip(prompts, answers, videos):
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "video", "video": video},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            if add_answer:
                messages.append({"role": "assistant", "content": answer})
            messages_list.append(messages)
        texts = [
            processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=not add_answer
            )
            for messages in messages_list
        ]
        metadata = [
            {
                "total_num_frames": len(video),
                "fps": row.fps,
                "frames_indices": list(range(len(video))),
            }
            for row, video in zip(batch, videos)
        ]
        inputs = processor(
            text=texts,
            videos=videos,
            video_metadata=metadata,
            do_sample_frames=False,
            padding=True,
            return_tensors="pt",
        )
        label_ids = _answer_ids(processor.tokenizer, answers)

    elif family in {"llava", "llava_next", "llava_next_video"}:
        texts = []
        for prompt, answer in zip(prompts, answers):
            suffix = answer if add_answer else ""
            texts.append(f"USER: <video>\n{prompt} ASSISTANT: {suffix}")
        inputs = processor(
            text=texts,
            videos=videos,
            do_sample_frames=False,
            padding=True,
            return_tensors="pt",
        )
        label_ids = _answer_ids(processor.tokenizer, answers)

    elif family in {"minicpm", "minicpm_v", "minicpm_v4"}:
        rendered = []
        generation_prompts = []
        for prompt, answer, video in zip(prompts, answers, videos):
            markers = "\n".join(["(<image>./</image>)"] * len(video))
            user_text = f"{markers}\n{prompt}"
            user_messages = [{"role": "user", "content": user_text}]
            generation_prompt = processor.tokenizer.apply_chat_template(
                user_messages, tokenize=False, add_generation_prompt=True
            )
            generation_prompts.append(generation_prompt)
            messages = list(user_messages)
            if add_answer:
                messages.append({"role": "assistant", "content": answer})
            rendered.append(
                processor.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=not add_answer
                )
            )
        inputs = processor(
            rendered,
            videos,
            max_slice_nums=1,
            use_image_id=False,
            return_tensors="pt",
            padding=True,
        )
        label_ids = (
            _contextual_answer_ids(processor.tokenizer, generation_prompts, answers)
            if add_answer
            else _answer_ids(processor.tokenizer, answers)
        )
    else:
        raise ValueError(f"Unsupported VLM family for video QA: {family}")

    return {
        "video_tensor": torch.stack([row.video_tensor for row in batch]),
        "processor_inputs": inputs,
        "label_ids": label_ids,
        "answer": answers,
        "question": [row.question for row in batch],
        "question_type": torch.tensor([row.question_type for row in batch], dtype=torch.long),
        "sample_id": [row.sample_id for row in batch],
        "vlm_frame_count": [len(video) for video in videos],
        "metadata": [row.metadata for row in batch],
    }
