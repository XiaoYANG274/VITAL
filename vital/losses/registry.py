import re
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class PlaceValueAwareNumericalSupervision(nn.Module):
    """Tokenization-robust place-value numeric token loss."""

    def __init__(
        self,
        digit_token_ids: Sequence[int],
        gamma: float = 0.5,
        min_weight: float = 0.25,
        max_weight: float = 4.0,
        reduction: str = "mean",
    ):
        super().__init__()

        digit_token_ids = torch.as_tensor(digit_token_ids, dtype=torch.long)
        if digit_token_ids.numel() != 10:
            raise ValueError("digit_token_ids must contain exactly 10 token ids for digits 0-9.")

        self.register_buffer("digit_token_ids", digit_token_ids, persistent=False)
        self.gamma = gamma
        self.min_weight = min_weight
        self.max_weight = max_weight
        self.reduction = reduction

    @staticmethod
    def _digit_place_exponents(numeric_string: str) -> dict:
        if "." in numeric_string:
            dot_pos = numeric_string.index(".")
        else:
            dot_pos = len(numeric_string)

        exponents = {}
        for idx, ch in enumerate(numeric_string):
            if not ch.isdigit():
                continue
            if idx < dot_pos:
                exp = dot_pos - idx - 1
            else:
                exp = -(idx - dot_pos)
            exponents[idx] = exp
        return exponents

    def _span_weight(self, numeric_string: str, span_start: int, span_end: int) -> float:
        exponents = self._digit_place_exponents(numeric_string)
        weight = 0.0
        for idx in range(span_start, span_end):
            if idx in exponents:
                weight += 10.0 ** (self.gamma * exponents[idx])
        return weight

    def forward(
        self,
        logits: torch.Tensor,
        token_ids: torch.Tensor,
        numeric_strings: List[str],
        token_spans: List[List[tuple]],
        loss_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            logits: [B, T, V] language-model logits, shifted to predict token_ids.
            token_ids: [B, T] shifted target token ids.
            numeric_strings: normalized numeric target strings, e.g. ["098.4"].
            token_spans: token_spans[b][t] = (char_start, char_end) into numeric_strings[b].
            loss_mask: optional [B, T] mask. 1 for numeric target tokens, 0 otherwise.
        """
        if logits.ndim != 3:
            raise ValueError("logits must have shape [B, T, V].")
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape [B, T].")

        batch_size, seq_len, _ = logits.shape
        if token_ids.shape != (batch_size, seq_len):
            raise ValueError("token_ids shape must match logits[:2].")
        if len(numeric_strings) != batch_size:
            raise ValueError("numeric_strings length must match batch size.")
        if len(token_spans) != batch_size:
            raise ValueError("token_spans length must match batch size.")

        device = logits.device
        digit_token_ids = self.digit_token_ids.to(device)
        losses = []
        weights = []

        for batch_idx in range(batch_size):
            raw_weights = []
            for token_idx in range(seq_len):
                if loss_mask is not None and loss_mask[batch_idx, token_idx].item() == 0:
                    raw_weights.append(0.0)
                    continue
                span_start, span_end = token_spans[batch_idx][token_idx]
                raw_weights.append(self._span_weight(numeric_strings[batch_idx], span_start, span_end))

            positive_weights = [weight for weight in raw_weights if weight > 0]
            mean_weight = sum(positive_weights) / max(len(positive_weights), 1)

            for token_idx in range(seq_len):
                if raw_weights[token_idx] <= 0:
                    continue

                span_start, span_end = token_spans[batch_idx][token_idx]
                span_text = numeric_strings[batch_idx][span_start:span_end]
                weight = raw_weights[token_idx] / max(mean_weight, 1e-12)
                weight = min(max(weight, self.min_weight), self.max_weight)

                target_token_id = token_ids[batch_idx, token_idx]
                digit_chars = re.findall(r"\d", span_text)

                if len(digit_chars) == 1:
                    true_digit = int(digit_chars[0])
                    digit_logits = logits[batch_idx, token_idx, digit_token_ids]
                    digit_probs = F.softmax(digit_logits.float(), dim=-1)
                    digit_values = torch.arange(10, device=device, dtype=digit_probs.dtype)
                    digit_distance = torch.abs(digit_values - true_digit)
                    token_loss = torch.sum(digit_probs * digit_distance)
                else:
                    token_loss = F.cross_entropy(
                        logits[batch_idx, token_idx].unsqueeze(0),
                        target_token_id.unsqueeze(0),
                        reduction="none",
                    ).squeeze(0)

                losses.append(token_loss)
                weights.append(torch.tensor(weight, device=device, dtype=token_loss.dtype))

        if len(losses) == 0:
            return logits.sum() * 0.0

        losses = torch.stack(losses)
        weights = torch.stack(weights)
        weighted_losses = losses * weights

        if self.reduction == "mean":
            return weighted_losses.sum() / weights.sum().clamp_min(1e-12)
        if self.reduction == "sum":
            return weighted_losses.sum()
        if self.reduction == "none":
            return weighted_losses
        raise ValueError(f"Unsupported reduction: {self.reduction}")


class CrossSampleOrdinalSupervision(nn.Module):
    """Tokenization-robust same-length numeric Cross-Sample Ordinal Supervision."""

    def __init__(
        self,
        temperature: float = 1.0,
        tie_margin: float = 3.0,
        gap_scale: float = 15.0,
        offsets: Sequence[int] = (1, 2, 4, 8),
        require_same_span_shape: bool = True,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive.")
        if tie_margin < 0:
            raise ValueError("tie_margin must be non-negative.")
        if gap_scale <= 0:
            raise ValueError("gap_scale must be positive.")

        offsets = sorted({int(offset) for offset in offsets if int(offset) > 0})
        if not offsets:
            raise ValueError("offsets must contain at least one positive integer.")
        if reduction not in {"mean", "sum", "none"}:
            raise ValueError("reduction must be mean, sum, or none.")

        self.temperature = float(temperature)
        self.tie_margin = float(tie_margin)
        self.gap_scale = float(gap_scale)
        self.offsets = tuple(offsets)
        self.require_same_span_shape = bool(require_same_span_shape)
        self.reduction = reduction

    @staticmethod
    def _integer_part(numeric_string: str) -> str:
        integer = numeric_string.split(".")[0].strip()
        return integer.lstrip("+").lstrip("-")

    @classmethod
    def _integer_digit_len(cls, numeric_string: str) -> int:
        return sum(ch.isdigit() for ch in cls._integer_part(numeric_string))

    @staticmethod
    def _span_shape(text: str) -> str:
        return "".join("D" if ch.isdigit() else ch for ch in text)

    @classmethod
    def _first_differing_digit_same_integer_length(cls, low_string: str, high_string: str) -> Optional[int]:
        low_int = cls._integer_part(low_string)
        high_int = cls._integer_part(high_string)
        if len(low_int) != len(high_int):
            return None

        low_start = low_string.find(low_int)
        high_start = high_string.find(high_int)
        if low_start < 0 or high_start < 0:
            return None

        for offset, (low_ch, high_ch) in enumerate(zip(low_int, high_int)):
            if low_ch == high_ch:
                continue
            if low_ch.isdigit() and high_ch.isdigit():
                return low_start + offset
            return None

        if "." in low_string and "." in high_string:
            low_dot = low_string.index(".")
            high_dot = high_string.index(".")
            low_frac = low_string[low_dot + 1:]
            high_frac = high_string[high_dot + 1:]
            for offset in range(min(len(low_frac), len(high_frac))):
                low_ch = low_frac[offset]
                high_ch = high_frac[offset]
                if low_ch == high_ch:
                    continue
                if low_ch.isdigit() and high_ch.isdigit():
                    return low_dot + 1 + offset
                return None

        return None

    @staticmethod
    def _find_covering_token(
        spans: List[Tuple[int, int]],
        char_position: int,
    ) -> Optional[Tuple[int, Tuple[int, int]]]:
        for token_position, span in enumerate(spans):
            if span is None or len(span) != 2:
                continue
            span_start, span_end = span
            if span_start is None or span_end is None:
                continue
            if span_start <= char_position < span_end:
                return token_position, (span_start, span_end)
        return None

    def analyze_pairs(
        self,
        token_ids: torch.Tensor,
        numeric_strings: List[str],
        token_spans: List[List[Tuple[int, int]]],
        target_values: Optional[torch.Tensor] = None,
        loss_mask: Optional[torch.Tensor] = None,
        vocab_size: Optional[int] = None,
        return_records: bool = False,
    ) -> Dict:
        """Run the exact ordinal filtering chain without requiring logits."""
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape [B, T].")
        batch_size, seq_len = token_ids.shape
        if len(numeric_strings) != batch_size:
            raise ValueError("numeric_strings length must match batch size.")
        if len(token_spans) != batch_size:
            raise ValueError("token_spans length must match batch size.")
        for spans in token_spans:
            if len(spans) != seq_len:
                raise ValueError("Every token_spans[b] must have length T.")

        if target_values is None:
            values = [float(text) for text in numeric_strings]
        else:
            if target_values.numel() != batch_size:
                raise ValueError("target_values must contain B elements.")
            values = target_values.detach().reshape(-1).float().cpu().tolist()

        token_ids_cpu = token_ids.detach().cpu()
        loss_mask_cpu = None
        if loss_mask is not None:
            if loss_mask.shape != (batch_size, seq_len):
                raise ValueError("loss_mask must have shape [B, T].")
            loss_mask_cpu = loss_mask.detach().to(device="cpu", dtype=torch.bool)

        sorted_indices = sorted(range(batch_size), key=lambda idx: values[idx])
        counts = {
            "initial_candidate_pairs": 0,
            "hr_gap_valid_pairs": 0,
            "same_length_pairs": 0,
            "span_compatible_pairs": 0,
            "final_valid_pairs": 0,
            "skipped_cross_length": 0,
            "skipped_no_diff": 0,
            "skipped_no_token": 0,
            "skipped_incomparable_span": 0,
            "skipped_mask": 0,
        }
        valid_specs = []
        candidate_records = []
        cross_length_sample_indices = set()

        for offset in self.offsets:
            if offset >= batch_size:
                continue
            for pos in range(batch_size - offset):
                low_idx = sorted_indices[pos]
                high_idx = sorted_indices[pos + offset]
                label_gap = values[high_idx] - values[low_idx]
                counts["initial_candidate_pairs"] += 1
                record = {
                    "offset": int(offset),
                    "low_index": int(low_idx),
                    "high_index": int(high_idx),
                    "low_hr": float(values[low_idx]),
                    "high_hr": float(values[high_idx]),
                    "hr_gap": float(label_gap),
                    "hr_gap_valid": False,
                    "same_length": False,
                    "span_compatible": False,
                    "final_valid": False,
                    "reason": None,
                }
                if label_gap <= self.tie_margin:
                    record["reason"] = "hr_gap"
                    if return_records:
                        candidate_records.append(record)
                    continue

                counts["hr_gap_valid_pairs"] += 1
                record["hr_gap_valid"] = True
                low_string = numeric_strings[low_idx]
                high_string = numeric_strings[high_idx]

                if self._integer_digit_len(low_string) != self._integer_digit_len(high_string):
                    counts["skipped_cross_length"] += 1
                    cross_length_sample_indices.update((low_idx, high_idx))
                    record["reason"] = "cross_length"
                    if return_records:
                        candidate_records.append(record)
                    continue

                counts["same_length_pairs"] += 1
                record["same_length"] = True
                diff_char_pos = self._first_differing_digit_same_integer_length(low_string, high_string)
                record["first_differing_digit"] = diff_char_pos
                if diff_char_pos is None:
                    counts["skipped_no_diff"] += 1
                    record["reason"] = "no_differing_digit"
                    if return_records:
                        candidate_records.append(record)
                    continue

                low_token_info = self._find_covering_token(token_spans[low_idx], diff_char_pos)
                high_token_info = self._find_covering_token(token_spans[high_idx], diff_char_pos)
                if low_token_info is None or high_token_info is None:
                    counts["skipped_no_token"] += 1
                    record["reason"] = "no_covering_token"
                    if return_records:
                        candidate_records.append(record)
                    continue

                low_token_pos, low_span = low_token_info
                high_token_pos, high_span = high_token_info
                low_piece = low_string[low_span[0]:low_span[1]]
                high_piece = high_string[high_span[0]:high_span[1]]
                record.update(
                    {
                        "low_token_position": int(low_token_pos),
                        "high_token_position": int(high_token_pos),
                        "low_span": list(low_span),
                        "high_span": list(high_span),
                        "low_piece": low_piece,
                        "high_piece": high_piece,
                    }
                )

                if self.require_same_span_shape and self._span_shape(low_piece) != self._span_shape(high_piece):
                    counts["skipped_incomparable_span"] += 1
                    record["reason"] = "incomparable_span"
                    if return_records:
                        candidate_records.append(record)
                    continue

                counts["span_compatible_pairs"] += 1
                record["span_compatible"] = True
                if loss_mask_cpu is not None:
                    if not loss_mask_cpu[low_idx, low_token_pos] or not loss_mask_cpu[high_idx, high_token_pos]:
                        counts["skipped_mask"] += 1
                        record["reason"] = "loss_mask"
                        if return_records:
                            candidate_records.append(record)
                        continue

                low_token_id = int(token_ids_cpu[low_idx, low_token_pos])
                high_token_id = int(token_ids_cpu[high_idx, high_token_pos])
                if vocab_size is not None and not (
                    0 <= low_token_id < vocab_size and 0 <= high_token_id < vocab_size
                ):
                    counts["skipped_no_token"] += 1
                    record["reason"] = "token_id_out_of_range"
                    if return_records:
                        candidate_records.append(record)
                    continue
                if low_token_id == high_token_id:
                    counts["skipped_no_diff"] += 1
                    record["reason"] = "identical_token_ids"
                    if return_records:
                        candidate_records.append(record)
                    continue

                counts["final_valid_pairs"] += 1
                record["final_valid"] = True
                record["reason"] = "valid"
                record["low_token_id"] = low_token_id
                record["high_token_id"] = high_token_id
                valid_specs.append(
                    {
                        "low_index": low_idx,
                        "high_index": high_idx,
                        "low_token_position": low_token_pos,
                        "high_token_position": high_token_pos,
                        "low_token_id": low_token_id,
                        "high_token_id": high_token_id,
                        "label_gap": label_gap,
                    }
                )
                if return_records:
                    candidate_records.append(record)

        assert counts["hr_gap_valid_pairs"] <= counts["initial_candidate_pairs"]
        assert counts["same_length_pairs"] <= counts["hr_gap_valid_pairs"]
        assert counts["span_compatible_pairs"] <= counts["same_length_pairs"]
        assert counts["final_valid_pairs"] <= counts["span_compatible_pairs"]
        counts.update(
            {
                "attempted_pairs": counts["hr_gap_valid_pairs"],
                "valid_pairs": counts["final_valid_pairs"],
                "pair_coverage": counts["final_valid_pairs"] / max(counts["hr_gap_valid_pairs"], 1),
                "_valid_pair_specs": valid_specs,
                "_cross_length_sample_indices": sorted(cross_length_sample_indices),
            }
        )
        if return_records:
            counts["_candidate_records"] = candidate_records
        return counts

    def forward(
        self,
        logits: torch.Tensor,
        token_ids: torch.Tensor,
        numeric_strings: List[str],
        token_spans: List[List[Tuple[int, int]]],
        target_values: Optional[torch.Tensor] = None,
        loss_mask: Optional[torch.Tensor] = None,
        return_stats: bool = False,
    ):
        if logits.ndim != 3:
            raise ValueError("logits must have shape [B, T, V].")
        if token_ids.shape != logits.shape[:2]:
            raise ValueError("token_ids shape must match logits[:2].")

        analysis = self.analyze_pairs(
            token_ids,
            numeric_strings,
            token_spans,
            target_values=target_values,
            loss_mask=loss_mask,
            vocab_size=logits.shape[-1],
        )
        pair_losses = []
        pair_weights = []
        for spec in analysis["_valid_pair_specs"]:
            low_logits = logits[spec["low_index"], spec["low_token_position"]].float()
            high_logits = logits[spec["high_index"], spec["high_token_position"]].float()
            high_pref = high_logits[spec["high_token_id"]] - high_logits[spec["low_token_id"]]
            low_pref = low_logits[spec["high_token_id"]] - low_logits[spec["low_token_id"]]
            margin = high_pref - low_pref
            pair_losses.append(F.softplus(-margin / self.temperature))
            pair_weights.append(min(1.0, spec["label_gap"] / self.gap_scale))

        stats = {key: value for key, value in analysis.items() if not key.startswith("_")}
        if not pair_losses:
            zero = logits.sum() * 0.0
            return (zero, stats) if return_stats else zero

        loss_vec = torch.stack(pair_losses)
        weight_vec = torch.tensor(pair_weights, device=loss_vec.device, dtype=loss_vec.dtype)
        weighted = loss_vec * weight_vec

        if self.reduction == "mean":
            loss = weighted.sum() / weight_vec.sum().clamp_min(1e-12)
        elif self.reduction == "sum":
            loss = weighted.sum()
        else:
            loss = weighted

        return (loss, stats) if return_stats else loss


class LossRegistry:
    """Weighted loss registry for baseline and future ablations."""

    def __init__(self, weights: Dict[str, float], configs: Optional[Dict[str, Dict]] = None):
        self.weights = {name: float(weight) for name, weight in weights.items()}
        self.configs = configs or {}
        self.mse = nn.MSELoss()
        self.l1 = nn.L1Loss()
        self.l_pv_module = None
        domain_cfg = self.configs.get("l_ord", {})
        self.l_ord = CrossSampleOrdinalSupervision(
            temperature=domain_cfg.get("temperature", 1.0),
            tie_margin=domain_cfg.get("tie_margin", 3.0),
            gap_scale=domain_cfg.get("gap_scale", 15.0),
            offsets=domain_cfg.get("offsets", (1, 2, 4, 8)),
            require_same_span_shape=domain_cfg.get("require_same_span_shape", True),
            reduction=domain_cfg.get("reduction", "mean"),
        )

    def compute(self, outputs: Dict[str, torch.Tensor]):
        total = None
        logs = {}

        if self.weights.get("text_ce", 0.0) != 0.0:
            val = outputs["text_ce"]
            total = val * self.weights["text_ce"] if total is None else total + val * self.weights["text_ce"]
            logs["text_ce"] = float(val.detach().item())

        if self.weights.get("l_aux", 0.0) != 0.0:
            val = self.mse(outputs["phys_pred_hr"], outputs["gt_hr"].to(dtype=outputs["phys_pred_hr"].dtype))
            total = val * self.weights["l_aux"] if total is None else total + val * self.weights["l_aux"]
            logs["l_aux"] = float(val.detach().item())

        if self.weights.get("l_pv", 0.0) != 0.0:
            required = (
                "lm_logits",
                "labels",
                "digit_token_ids",
                "numeric_strings",
                "numeric_token_spans",
                "numeric_loss_mask",
            )
            missing = [name for name in required if name not in outputs]
            if missing:
                raise NotImplementedError(f"l_pv Place-Value-Aware Numerical Supervision is missing required outputs: {missing}")

            digit_token_ids = tuple(int(x) for x in outputs["digit_token_ids"])
            if self.l_pv_module is None or tuple(int(x) for x in self.l_pv_module.digit_token_ids.tolist()) != digit_token_ids:
                self.l_pv_module = PlaceValueAwareNumericalSupervision(digit_token_ids)

            shift_logits = outputs["lm_logits"][..., :-1, :].contiguous()
            shift_labels = outputs["labels"][..., 1:].contiguous()
            numeric_loss_mask = outputs["numeric_loss_mask"].to(device=shift_logits.device)
            mask_bool = numeric_loss_mask.bool()

            val = self.l_pv_module(
                shift_logits,
                shift_labels,
                outputs["numeric_strings"],
                outputs["numeric_token_spans"],
                loss_mask=numeric_loss_mask,
            )
            numeric_ce = (
                F.cross_entropy(shift_logits[mask_bool], shift_labels[mask_bool], reduction="mean")
                if bool(mask_bool.any())
                else shift_logits.sum() * 0.0
            )
            total = val * self.weights["l_pv"] if total is None else total + val * self.weights["l_pv"]
            logs["l_pv"] = float(val.detach().item())
            logs["l_pv_ce"] = float(numeric_ce.detach().item())

        if self.weights.get("l_ord", 0.0) != 0.0:
            required = (
                "lm_logits",
                "labels",
                "numeric_strings",
                "numeric_token_spans",
                "numeric_loss_mask",
                "gt_hr",
            )
            missing = [name for name in required if name not in outputs]
            if missing:
                raise NotImplementedError(f"l_ord Cross-Sample Ordinal Supervision is missing required outputs: {missing}")

            shift_logits = outputs["lm_logits"][..., :-1, :].contiguous()
            shift_labels = outputs["labels"][..., 1:].contiguous()
            numeric_loss_mask = outputs["numeric_loss_mask"].to(device=shift_logits.device)
            val, stats = self.l_ord(
                shift_logits,
                shift_labels,
                outputs["numeric_strings"],
                outputs["numeric_token_spans"],
                target_values=outputs["gt_hr"],
                loss_mask=numeric_loss_mask,
                return_stats=True,
            )
            total = (
                val * self.weights["l_ord"]
                if total is None
                else total + val * self.weights["l_ord"]
            )
            logs["l_ord"] = float(val.detach().item())
            logs["l_ord_valid_pairs"] = float(stats["valid_pairs"])
            logs["l_ord_pair_coverage"] = float(stats["pair_coverage"])

        if total is None:
            raise ValueError("At least one loss weight must be non-zero.")
        logs["total"] = float(total.detach().item())
        return total, logs


def build_loss_registry(loss_cfg) -> LossRegistry:
    allowed = {"text_ce", "l_aux", "l_pv", "l_ord"}
    unknown = set(dict(loss_cfg)) - allowed
    if unknown:
        raise ValueError(f"Unknown loss keys: {sorted(unknown)}; expected {sorted(allowed)}")
    weights = {}
    configs = {}
    for name, cfg in dict(loss_cfg).items():
        if isinstance(cfg, dict):
            cfg_dict = dict(cfg)
        else:
            cfg_dict = dict(cfg) if hasattr(cfg, "items") else dict(vars(cfg))
        weights[name] = cfg_dict.get("weight", 0.0)
        configs[name] = cfg_dict
    return LossRegistry(weights, configs)
