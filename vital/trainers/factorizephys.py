from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import Accelerator
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import set_seed

from vital.data import BalancedDomainSampler, MultiSourceRPPGDataset, collate_phys_batch
from vital.models import load_encoder_weights, load_factorizephys


class WaveformHRHead(nn.Module):
    def __init__(self, frames: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(frames - 1, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, waveform):
        return self.net(waveform).squeeze(-1)


def negative_pearson_loss(prediction, target, eps: float = 1e-8):
    prediction = prediction - prediction.mean(dim=-1, keepdim=True)
    target = target - target.mean(dim=-1, keepdim=True)
    numerator = (prediction * target).sum(dim=-1)
    denominator = torch.sqrt(
        prediction.square().sum(dim=-1) * target.square().sum(dim=-1) + eps
    )
    return (1.0 - numerator / denominator.clamp_min(eps)).mean()


class FactorizePhysTrainer:
    """Source-only dual waveform/HR training under a strict DG protocol."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.accelerator = Accelerator(
            mixed_precision=str(cfg.train.mixed_precision),
            gradient_accumulation_steps=int(cfg.train.grad_accum),
        )
        self.device = self.accelerator.device

    def train(self):
        cfg = self.cfg
        set_seed(int(cfg.seed))
        output_dir = Path(cfg.paths.output_root) / cfg.experiment.name / "factorizephys"
        output_dir.mkdir(parents=True, exist_ok=True)

        dataset = MultiSourceRPPGDataset(
            list(cfg.data.sources),
            max_frames=int(cfg.data.max_frames),
            image_size=int(cfg.data.image_size),
            require_ppg=True,
            filter_missing=True,
        )
        sampler = BalancedDomainSampler(dataset.domain_ids, seed=int(cfg.seed))
        loader = DataLoader(
            dataset,
            batch_size=int(cfg.train.batch_size),
            sampler=sampler,
            num_workers=int(cfg.train.num_workers),
            pin_memory=True,
            persistent_workers=int(cfg.train.num_workers) > 0,
            collate_fn=collate_phys_batch,
        )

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
        )
        init_checkpoint = getattr(cfg.factorizephys, "init_checkpoint", None)
        if init_checkpoint:
            checkpoint_path = Path(init_checkpoint).expanduser()
            load_encoder_weights(encoder, str(checkpoint_path), map_location="cpu", strict=True)
            self.accelerator.print(f"Initialized FactorizePhys from PPG checkpoint: {checkpoint_path}")
        hr_head = WaveformHRHead(
            int(cfg.data.max_frames),
            hidden_dim=int(cfg.factorizephys.hr_hidden_dim),
        )
        parameters = list(encoder.parameters()) + list(hr_head.parameters())
        optimizer = torch.optim.AdamW(
            parameters,
            lr=float(cfg.train.lr),
            weight_decay=float(cfg.train.weight_decay),
        )
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=float(cfg.train.lr),
            epochs=int(cfg.train.epochs),
            steps_per_epoch=max(1, len(loader)),
            pct_start=float(cfg.train.warmup_ratio),
        )
        encoder, hr_head, optimizer, scheduler, loader = self.accelerator.prepare(
            encoder, hr_head, optimizer, scheduler, loader
        )
        mse = nn.MSELoss()
        smooth_l1 = nn.SmoothL1Loss(beta=10.0)

        if self.accelerator.is_main_process:
            (output_dir / "resolved_config.yaml").write_text(
                OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8"
            )

        for epoch in range(1, int(cfg.train.epochs) + 1):
            sampler.set_epoch(epoch)
            encoder.train()
            hr_head.train()
            totals = {"loss": 0.0, "waveform": 0.0, "hr": 0.0}
            for step, batch in enumerate(
                tqdm(loader, desc=f"FactorizePhys {epoch}", disable=not self.accelerator.is_main_process)
            ):
                with self.accelerator.accumulate(encoder, hr_head):
                    outputs = encoder(batch["video_tensor"].to(self.device))
                    pred_ppg = outputs[0] if isinstance(outputs, (tuple, list)) else outputs
                    gt_ppg = batch["gt_ppg"].to(self.device, dtype=pred_ppg.dtype)
                    if pred_ppg.shape[-1] != gt_ppg.shape[-1]:
                        gt_ppg = F.interpolate(
                            gt_ppg.unsqueeze(1), size=pred_ppg.shape[-1], mode="linear", align_corners=False
                        ).squeeze(1)
                    pred_hr = hr_head(pred_ppg)
                    gt_hr = batch["gt_hr"].to(self.device, dtype=pred_hr.dtype)
                    waveform_loss = negative_pearson_loss(pred_ppg, gt_ppg)
                    hr_loss = mse(pred_hr, gt_hr) + smooth_l1(pred_hr, gt_hr)
                    loss = waveform_loss + float(cfg.factorizephys.hr_weight) * hr_loss
                    self.accelerator.backward(loss)
                    if self.accelerator.sync_gradients:
                        self.accelerator.clip_grad_norm_(parameters, float(cfg.train.max_grad_norm))
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                totals["loss"] += float(loss.detach())
                totals["waveform"] += float(waveform_loss.detach())
                totals["hr"] += float(hr_loss.detach())
                if self.accelerator.is_main_process and step % int(cfg.train.log_every_steps) == 0:
                    print(
                        f"epoch={epoch} step={step} loss={loss.item():.4f} "
                        f"waveform={waveform_loss.item():.4f} hr={hr_loss.item():.4f}",
                        flush=True,
                    )
            if self.accelerator.is_main_process:
                count = max(1, len(loader))
                row = {"epoch": epoch, **{key: value / count for key, value in totals.items()}}
                with (output_dir / "train_metrics.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row) + "\n")

        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process:
            final_dir = output_dir / "final"
            final_dir.mkdir(parents=True, exist_ok=True)
            torch.save(self.accelerator.unwrap_model(encoder).state_dict(), final_dir / "encoder.pt")
            torch.save(self.accelerator.unwrap_model(hr_head).state_dict(), final_dir / "hr_head.pt")
        self.accelerator.wait_for_everyone()
