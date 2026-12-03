from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from accelerate import Accelerator
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import set_seed

from vital.data import BalancedDomainSampler, MultiSourceRPPGDataset, collate_phys_batch
from vital.models import AuxiliaryHRHead, PhysProjector, resolve_model_hidden_size


class ProjectorPretrainer:
    """Train physiology-to-VLM projection without accessing the target domain."""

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
        output_dir = Path(cfg.paths.output_root) / cfg.experiment.name / "projector"
        output_dir.mkdir(parents=True, exist_ok=True)
        encoder_path = (
            Path(cfg.paths.output_root)
            / cfg.experiment.name
            / "factorizephys"
            / "final"
            / "encoder.pt"
        )
        if not encoder_path.is_file():
            raise FileNotFoundError(f"Run FactorizePhys training first: {encoder_path}")

        dataset = MultiSourceRPPGDataset(
            list(cfg.data.sources),
            max_frames=int(cfg.data.max_frames),
            image_size=int(cfg.data.image_size),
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

        hidden_size = resolve_model_hidden_size(cfg.model)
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
        )
        aux_head = AuxiliaryHRHead(llm_dim=hidden_size)
        parameters = list(projector.proj.parameters()) + list(aux_head.parameters())
        optimizer = torch.optim.AdamW(
            parameters,
            lr=float(cfg.train.lr),
            weight_decay=float(cfg.train.weight_decay),
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, int(cfg.train.epochs) * len(loader))
        )
        projector, aux_head, optimizer, scheduler, loader = self.accelerator.prepare(
            projector, aux_head, optimizer, scheduler, loader
        )
        mse = nn.MSELoss()
        l1 = nn.L1Loss()

        if self.accelerator.is_main_process:
            (output_dir / "resolved_config.yaml").write_text(
                OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8"
            )
            print(f"projector hidden_size={hidden_size}", flush=True)

        for epoch in range(1, int(cfg.train.epochs) + 1):
            sampler.set_epoch(epoch)
            projector.train()
            aux_head.train()
            total = 0.0
            for step, batch in enumerate(
                tqdm(loader, desc=f"Projector {epoch}", disable=not self.accelerator.is_main_process)
            ):
                with self.accelerator.accumulate(projector, aux_head):
                    embeddings = projector(batch["video_tensor"].to(self.device))
                    prediction = aux_head(embeddings)
                    target = batch["gt_hr"].to(self.device, dtype=prediction.dtype)
                    loss = mse(prediction, target) + l1(prediction, target)
                    self.accelerator.backward(loss)
                    if self.accelerator.sync_gradients:
                        self.accelerator.clip_grad_norm_(parameters, float(cfg.train.max_grad_norm))
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                total += float(loss.detach())
                if self.accelerator.is_main_process and step % int(cfg.train.log_every_steps) == 0:
                    print(f"epoch={epoch} step={step} projector_loss={loss.item():.4f}", flush=True)
            if self.accelerator.is_main_process:
                print(f"epoch={epoch} projector_loss={total / max(1, len(loader)):.4f}", flush=True)

        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process:
            final_dir = output_dir / "final"
            final_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                self.accelerator.unwrap_model(projector).proj.state_dict(),
                final_dir / "fp_proj.pt",
            )
            torch.save(
                self.accelerator.unwrap_model(aux_head).state_dict(),
                final_dir / "aux_hr_head.pt",
            )
        self.accelerator.wait_for_everyone()
