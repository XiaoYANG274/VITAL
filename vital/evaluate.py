from __future__ import annotations

import json
import re
from pathlib import Path

import torch
from peft import PeftModel
from torch.utils.data import DataLoader
from tqdm import tqdm

from vital.data import RPPGDataset, collate_phys_batch, collate_vlm_batch
from vital.metrics import regression_metrics
from vital.models import (
    AuxiliaryHRHead,
    PhysProjector,
    PhysTokenInjector,
    get_vlm_backend,
    load_encoder_weights,
    load_factorizephys,
    resolve_model_hidden_size,
    resolve_model_path,
)
from vital.trainers.common import move_inputs_to_device
from vital.trainers.factorizephys import WaveformHRHead


def parse_hr(text: str):
    values = [float(value) for value in re.findall(r"[-+]?\d+(?:\.\d+)?", text)]
    values = [value for value in values if 30.0 <= value <= 220.0]
    return values[-1] if values else None


class TargetEvaluator:
    """Standalone target-domain evaluation; never imported by a trainer."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _dataset(self):
        target = self.cfg.data.target
        return RPPGDataset(
            str(target.dataset_info),
            domain=str(target.domain),
            domain_id=int(target.domain_id),
            max_frames=int(self.cfg.data.max_frames),
            image_size=int(self.cfg.data.image_size),
            filter_missing=True,
        )

    def _write(self, stage, rows, predictions, targets):
        metrics = regression_metrics(predictions, targets)
        metrics["total"] = len(targets)
        metrics["parse_failures"] = sum(value is None for value in predictions)
        output = (
            Path(self.cfg.paths.output_root)
            / self.cfg.experiment.name
            / "evaluation"
        )
        output.mkdir(parents=True, exist_ok=True)
        path = output / f"{stage}_{self.cfg.data.target.domain}.json"
        path.write_text(
            json.dumps({"metrics": metrics, "results": rows}, indent=2),
            encoding="utf-8",
        )
        return metrics

    @torch.no_grad()
    def evaluate_factorizephys(self):
        cfg = self.cfg
        root = Path(cfg.paths.output_root) / cfg.experiment.name
        checkpoint = root / "factorizephys" / "final"
        model_cls, model_config = load_factorizephys(str(cfg.factorizephys.toolbox_root))
        model_config.update(
            {
                "MD_FSAM": bool(cfg.factorizephys.use_fsam),
                "MD_RESIDUAL": True,
                "MD_INFERENCE": True,
                "frames": int(cfg.data.max_frames),
            }
        )
        encoder = model_cls(
            frames=int(cfg.data.max_frames),
            md_config=model_config,
            in_channels=3,
            dropout=float(cfg.factorizephys.dropout),
            device=self.device,
        ).to(self.device)
        load_encoder_weights(encoder, str(checkpoint / "encoder.pt"), self.device)
        head = WaveformHRHead(
            int(cfg.data.max_frames), int(cfg.factorizephys.hr_hidden_dim)
        ).to(self.device)
        head.load_state_dict(
            torch.load(checkpoint / "hr_head.pt", map_location=self.device, weights_only=True)
        )
        encoder.eval()
        head.eval()
        loader = DataLoader(
            self._dataset(),
            batch_size=int(cfg.eval.batch_size),
            shuffle=False,
            num_workers=int(cfg.eval.num_workers),
            collate_fn=collate_phys_batch,
        )
        rows, predictions, targets = [], [], []
        for batch in tqdm(loader, desc="FactorizePhys target evaluation"):
            output = encoder(batch["video_tensor"].to(self.device))
            waveform = output[0] if isinstance(output, (tuple, list)) else output
            values = head(waveform).float().cpu().tolist()
            ground_truth = batch["gt_hr"].tolist()
            predictions.extend(values)
            targets.extend(ground_truth)
            rows.extend(
                {
                    "sample_id": sample_id,
                    "pred_hr": prediction,
                    "gt_hr": target,
                    "abs_err": abs(prediction - target),
                }
                for sample_id, prediction, target in zip(
                    batch["sample_id"], values, ground_truth
                )
            )
        return self._write("factorizephys", rows, predictions, targets)

    @torch.no_grad()
    def evaluate_projector(self):
        cfg = self.cfg
        root = Path(cfg.paths.output_root) / cfg.experiment.name
        llm_dim = resolve_model_hidden_size(cfg.model)
        projector = PhysProjector(
            encoder_ckpt=str(root / "factorizephys" / "final" / "encoder.pt"),
            llm_dim=llm_dim,
            frames=int(cfg.data.max_frames),
            spatial_size=int(cfg.model.projector.spatial_size),
            hidden_dim=int(cfg.model.projector.hidden_dim),
            freeze_encoder=True,
            device=self.device,
            num_tokens=int(cfg.model.num_phys_tokens),
            toolbox_root=str(cfg.factorizephys.toolbox_root),
        ).to(self.device)
        projector.load_projector(
            str(root / "projector" / "final" / "fp_proj.pt"), self.device
        )
        head = AuxiliaryHRHead(llm_dim).to(self.device)
        head.load_state_dict(
            torch.load(
                root / "projector" / "final" / "aux_hr_head.pt",
                map_location=self.device,
                weights_only=True,
            )
        )
        projector.eval()
        head.eval()
        loader = DataLoader(
            self._dataset(),
            batch_size=int(cfg.eval.batch_size),
            shuffle=False,
            num_workers=int(cfg.eval.num_workers),
            collate_fn=collate_phys_batch,
        )
        rows, predictions, targets = [], [], []
        for batch in tqdm(loader, desc="Projector target evaluation"):
            values = head(projector(batch["video_tensor"].to(self.device))).float().cpu().tolist()
            ground_truth = batch["gt_hr"].tolist()
            predictions.extend(values)
            targets.extend(ground_truth)
            rows.extend(
                {
                    "sample_id": sample_id,
                    "pred_hr": prediction,
                    "gt_hr": target,
                    "abs_err": abs(prediction - target),
                }
                for sample_id, prediction, target in zip(
                    batch["sample_id"], values, ground_truth
                )
            )
        return self._write("projector", rows, predictions, targets)

    @torch.no_grad()
    def evaluate_vlm(self, stage: str):
        cfg = self.cfg
        root = Path(cfg.paths.output_root) / cfg.experiment.name
        checkpoint_name = str(cfg.eval.stage2_checkpoint)
        checkpoint = (
            root / "stage1" / "final"
            if stage == "stage1"
            else root / "stage2" / checkpoint_name
        )
        encoder_path = root / "factorizephys" / "final" / "encoder.pt"
        family = str(cfg.model.family)
        backend = get_vlm_backend(family)
        dtype = torch.bfloat16 if str(cfg.eval.mixed_precision) == "bf16" else torch.float16
        processor, model = backend.load(resolve_model_path(cfg.model), dtype)
        backend.prepare_tokenizer(processor, model)
        if processor.tokenizer.pad_token_id is None:
            processor.tokenizer.pad_token = processor.tokenizer.eos_token
        injector = PhysTokenInjector(str(cfg.model.phys_token))
        injector.add_token(processor, model, resize_token_embeddings=backend.resize_token_embeddings)
        hidden_size = backend.hidden_size(model)
        model = PeftModel.from_pretrained(model, checkpoint).to(self.device)
        model.eval()
        projector = PhysProjector(
            encoder_ckpt=str(encoder_path),
            llm_dim=hidden_size,
            frames=int(cfg.data.max_frames),
            spatial_size=int(cfg.model.projector.spatial_size),
            hidden_dim=int(cfg.model.projector.hidden_dim),
            freeze_encoder=True,
            device=self.device,
            num_tokens=int(cfg.model.num_phys_tokens),
            toolbox_root=str(cfg.factorizephys.toolbox_root),
        ).to(self.device)
        projector.load_projector(str(checkpoint / "fp_proj.pt"), self.device)
        projector.eval()
        use_video = stage == "stage2"
        collate = lambda batch: collate_vlm_batch(
            batch,
            processor=processor,
            family=family,
            prompt=str(cfg.model.prompt),
            phys_token=str(cfg.model.phys_token),
            num_phys_tokens=int(cfg.model.num_phys_tokens),
            add_answer=False,
            use_video=use_video,
            num_video_frames=int(cfg.data.vlm_num_frames),
        )
        loader = DataLoader(
            self._dataset(),
            batch_size=int(cfg.eval.batch_size),
            shuffle=False,
            num_workers=int(cfg.eval.num_workers),
            collate_fn=collate,
        )
        rows, predictions, targets = [], [], []
        for batch in tqdm(loader, desc=f"{stage} target evaluation"):
            inputs = move_inputs_to_device(batch["processor_inputs"], self.device)
            embeddings = projector(batch["video_tensor"].to(self.device))
            prepared = backend.prepare_inputs(model, inputs, embeddings, injector)
            generated = backend.generate(
                model, prepared, max_new_tokens=int(cfg.eval.max_new_tokens)
            )
            texts = [
                value.strip()
                for value in processor.tokenizer.batch_decode(generated, skip_special_tokens=True)
            ]
            values = [parse_hr(text) for text in texts]
            ground_truth = batch["gt_hr"].tolist()
            predictions.extend(values)
            targets.extend(ground_truth)
            rows.extend(
                {
                    "sample_id": sample_id,
                    "text": text,
                    "pred_hr": prediction,
                    "gt_hr": target,
                    "abs_err": None if prediction is None else abs(prediction - target),
                }
                for sample_id, text, prediction, target in zip(
                    batch["sample_id"], texts, values, ground_truth
                )
            )
        return self._write(stage, rows, predictions, targets)

    def run(self):
        stage = str(self.cfg.eval.stage).lower()
        if stage == "factorizephys":
            return self.evaluate_factorizephys()
        if stage == "projector":
            return self.evaluate_projector()
        if stage in {"stage1", "stage2"}:
            return self.evaluate_vlm(stage)
        raise ValueError("eval.stage must be factorizephys, projector, stage1, or stage2")
