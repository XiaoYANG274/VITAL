import re

import torch

def _parse_hr(text: str):
    vals = [float(x) for x in re.findall(r"[-+]?\d+(?:\.\d+)?", text)]
    vals = [val for val in vals if 30.0 <= val <= 220.0]
    return vals[-1] if vals else None


def _format_metric(value):
    return "nan" if value is None else f"{float(value):.4f}"


def freeze_visual_lora_params(model):
    frozen = 0
    visual_markers = ("visual", "vision", "vpm", "resampler", "multi_modal_projector")
    for name, param in model.named_parameters():
        name_l = name.lower()
        if any(marker in name_l for marker in visual_markers) and "lora_" in name_l:
            frozen += param.numel() if param.requires_grad else 0
            param.requires_grad = False
    return frozen


def _move_to_device(value, device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_move_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_to_device(item, device) for item in value)
    return value


def move_inputs_to_device(inputs, device):
    return _move_to_device(dict(inputs), device)


def get_digit_token_ids(tokenizer):
    digit_token_ids = []
    for digit in range(10):
        digit_text = str(digit)
        token_ids = tokenizer(digit_text, add_special_tokens=False)["input_ids"]
        matching_ids = [
            token_id
            for token_id in token_ids
            if tokenizer.decode(
                [token_id],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            ).strip()
            == digit_text
        ]
        if len(matching_ids) != 1:
            raise ValueError(
                f"Digit {digit} does not contain exactly one standalone digit token: "
                f"ids={token_ids}, matches={matching_ids}"
            )
        digit_token_ids.append(matching_ids[0])
    return digit_token_ids


def analyze_numeric_ntl_targets(labels, label_ids, numeric_strings, tokenizer, device):
    """Align shifted LM targets to numeric character spans and expose audit metadata."""
    shift_len = labels.shape[1] - 1
    token_spans = [[(0, 0) for _ in range(shift_len)] for _ in range(labels.shape[0])]
    loss_mask = torch.zeros((labels.shape[0], shift_len), dtype=torch.float32, device=device)
    debug_rows = []

    encoded = tokenizer(
        numeric_strings,
        add_special_tokens=False,
        return_offsets_mapping=True,
        padding=True,
    )
    offset_mappings = encoded["offset_mapping"]
    standalone_input_ids = encoded["input_ids"]
    standalone_attention_mask = encoded["attention_mask"]

    for batch_idx in range(labels.shape[0]):
        target_positions = (labels[batch_idx] != -100).nonzero(as_tuple=False).flatten().tolist()
        target_ids = labels[batch_idx, target_positions].detach().cpu()
        input_ids = torch.as_tensor(standalone_input_ids[batch_idx], dtype=torch.long)
        attention_mask = torch.as_tensor(
            standalone_attention_mask[batch_idx], dtype=torch.bool
        )
        standalone_ids = input_ids[attention_mask]
        standalone_offsets = [
            tuple(map(int, offset))
            for offset, is_valid in zip(offset_mappings[batch_idx], attention_mask.tolist())
            if is_valid
        ]
        alignment_start = None
        for start in range(len(standalone_ids) - len(target_ids) + 1):
            if torch.equal(standalone_ids[start : start + len(target_ids)], target_ids.long()):
                alignment_start = start
                break
        if alignment_start is None:
            raise ValueError(
                f"Could not align contextual numeric tokens to standalone offsets "
                f"for batch index {batch_idx}"
            )
        aligned_offsets = standalone_offsets[
            alignment_start : alignment_start + len(target_positions)
        ]

        aligned_positions = []
        for answer_idx, span in enumerate(aligned_offsets):
            label_pos = target_positions[answer_idx]
            shift_idx = label_pos - 1
            if shift_idx < 0 or shift_idx >= shift_len:
                continue

            span_start, span_end = tuple(map(int, span))
            if span_end <= span_start:
                continue

            token_spans[batch_idx][shift_idx] = (span_start, span_end)
            loss_mask[batch_idx, shift_idx] = 1.0
            aligned_positions.append(
                {
                    "answer_index": int(answer_idx),
                    "label_position": int(label_pos),
                    "logit_position": int(shift_idx),
                    "token_id": int(target_ids[answer_idx]),
                    "span": [span_start, span_end],
                }
            )

        raw_answer = label_ids[batch_idx].detach().cpu()
        raw_answer = raw_answer[raw_answer != tokenizer.pad_token_id].tolist()
        debug_rows.append(
            {
                "numeric_string": numeric_strings[batch_idx],
                "raw_label_ids": [int(token_id) for token_id in raw_answer],
                "contextual_target_ids": [int(token_id) for token_id in target_ids.tolist()],
                "standalone_input_ids": [int(token_id) for token_id in standalone_ids.tolist()],
                "standalone_offsets": [list(offset) for offset in standalone_offsets],
                "alignment_start": int(alignment_start),
                "dropped_standalone_prefix_tokens": int(alignment_start),
                "target_positions": [int(position) for position in target_positions],
                "aligned_positions": aligned_positions,
            }
        )

    return token_spans, loss_mask, debug_rows


def build_numeric_ntl_targets(labels, label_ids, numeric_strings, tokenizer, device):
    token_spans, loss_mask, _ = analyze_numeric_ntl_targets(
        labels,
        label_ids,
        numeric_strings,
        tokenizer,
        device,
    )
    return token_spans, loss_mask
