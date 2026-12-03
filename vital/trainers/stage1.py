from __future__ import annotations

from pathlib import Path

import torch
from accelerate import Accelerator
from omegaconf import OmegaConf
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup, set_seed

from vital.data import BalancedDomainSampler, MultiSourceRPPGDataset, collate_vlm_batch, format_hr_target
from vital.losses import build_loss_registry
from vital.models import (
    AuxiliaryHRHead,
    PhysProjector,
    PhysTokenInjector,
    build_labels_for_answer,
    get_vlm_backend,
    resolve_model_path,
)
from vital.trainers.common import (
    build_numeric_ntl_targets,
    freeze_visual_lora_params,
    get_digit_token_ids,
    move_inputs_to_device,
)


class Stage1Trainer:
    """Physiology-only VLM alignment on source domains."""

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
        run_root = Path(cfg.paths.output_root) / cfg.experiment.name
        output_dir = run_root / "stage1"
        output_dir.mkdir(parents=True, exist_ok=True)
        projector_dir = run_root / "projector" / "final"
        encoder_path = run_root / "factorizephys" / "final" / "encoder.pt"
        required = [
            encoder_path,
            projector_dir / "fp_proj.pt",
            projector_dir / "aux_hr_head.pt",
        ]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError("Missing prerequisite checkpoints:\n" + "\n".join(missing))

        family = str(cfg.model.family)
        backend = get_vlm_backend(family)
        dtype = torch.bfloat16 if str(cfg.train.mixed_precision) == "bf16" else torch.float16
        processor, llm = backend.load(resolve_model_path(cfg.model), dtype)
        backend.prepare_tokenizer(processor, llm)
        if processor.tokenizer.pad_token_id is None:
            processor.tokenizer.pad_token = processor.tokenizer.eos_token
        injector = PhysTokenInjector(str(cfg.model.phys_token))
        injector.add_token(processor, llm, resize_token_embeddings=backend.resize_token_embeddings)
        hidden_size = backend.hidden_size(llm)

        lora = LoraConfig(
            r=int(cfg.model.lora.rank),
            lora_alpha=int(cfg.model.lora.rank) * 2,
            target_modules="all-linear",
            exclude_modules=None if bool(cfg.model.lora.train_vision) else backend.lora_exclude_modules(),
            lora_dropout=float(cfg.model.lora.dropout),
            bias="none",
        )
        llm = get_peft_model(llm, lora)
        if not bool(cfg.model.lora.train_vision):
            freeze_visual_lora_params(llm)
        backend.enable_input_require_grads(llm)
        if bool(cfg.train.gradient_checkpointing):
            backend.enable_gradient_checkpointing(llm)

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
        projector.load_projector(str(projector_dir / "fp_proj.pt"), map_location=self.device)
        aux_head = AuxiliaryHRHead(hidden_size)
        aux_head.load_state_dict(
            torch.load(projector_dir / "aux_hr_head.pt", map_location=self.device, weights_only=True)
        )
        aux_head.eval()
        for parameter in aux_head.parameters():
            parameter.requires_grad = False

        dataset = MultiSourceRPPGDataset(
            list(cfg.data.sources),
            max_frames=int(cfg.data.max_frames),
            image_size=int(cfg.data.image_size),
            filter_missing=True,
        )
        sampler = BalancedDomainSampler(dataset.domain_ids, seed=int(cfg.seed))
        collate = lambda batch: collate_vlm_batch(
            batch,
            processor=processor,
            family=family,
            prompt=str(cfg.model.prompt),
            phys_token=str(cfg.model.phys_token),
            num_phys_tokens=int(cfg.model.num_phys_tokens),
            add_answer=True,
            use_video=False,
            num_video_frames=int(cfg.data.vlm_num_frames),
        )
        loader = DataLoader(
            dataset,
            batch_size=int(cfg.train.batch_size),
            sampler=sampler,
            num_workers=int(cfg.train.num_workers),
            pin_memory=True,
            persistent_workers=int(cfg.train.num_workers) > 0,
            collate_fn=collate,
        )

        loss_registry = build_loss_registry(cfg.losses)
        if loss_registry.weights.get("l_ord", 0.0) and int(cfg.train.batch_size) < 2:
            raise ValueError("L_ord requires batch_size >= 2 per process")
        digit_ids = get_digit_token_ids(processor.tokenizer)
        trainable = [parameter for parameter in llm.parameters() if parameter.requires_grad]
        trainable += [parameter for parameter in projector.parameters() if parameter.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable, lr=float(cfg.train.lr), weight_decay=float(cfg.train.weight_decay)
        )
        updates = max(1, len(loader) * int(cfg.train.epochs))
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(float(cfg.train.warmup_ratio) * updates),
            num_training_steps=updates,
        )
        llm, projector, aux_head, optimizer, scheduler, loader = self.accelerator.prepare(
            llm, projector, aux_head, optimizer, scheduler, loader
        )

        if self.accelerator.is_main_process:
            (output_dir / "resolved_config.yaml").write_text(
                OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8"
            )

        for epoch in range(1, int(cfg.train.epochs) + 1):
            sampler.set_epoch(epoch)
            llm.train()
            projector.train()
            aux_head.eval()
            total = 0.0
            for step, batch in enumerate(
                tqdm(loader, desc=f"Stage1 {epoch}", disable=not self.accelerator.is_main_process)
            ):
                with self.accelerator.accumulate(llm, projector):
                    inputs = move_inputs_to_device(batch["processor_inputs"], self.device)
                    embeddings = projector(batch["video_tensor"].to(self.device))
                    prepared = backend.prepare_inputs(llm, inputs, embeddings, injector)
                    labels = build_labels_for_answer(
                        inputs, batch["label_ids"], processor.tokenizer, self.device
                    )
                    numeric_strings = [format_hr_target(value) for value in batch["gt_hr"].tolist()]
                    spans, mask = build_numeric_ntl_targets(
                        labels,
                        batch["label_ids"],
                        numeric_strings,
                        processor.tokenizer,
                        self.device,
                    )
                    outputs = backend.forward(llm, prepared, labels)
                    pred_hr = aux_head(embeddings)
                    loss, logs = loss_registry.compute(
                        {
                            "text_ce": outputs.loss,
                            "phys_pred_hr": pred_hr,
                            "lm_logits": outputs.logits,
                            "labels": labels,
                            "digit_token_ids": digit_ids,
                            "numeric_strings": numeric_strings,
                            "numeric_token_spans": spans,
                            "numeric_loss_mask": mask,
                            "gt_hr": batch["gt_hr"].to(self.device),
                            "domain_id": batch["domain_id"].to(self.device),
                            "phys_features": embeddings,
                        }
                    )
                    self.accelerator.backward(loss)
                    if self.accelerator.sync_gradients:
                        self.accelerator.clip_grad_norm_(trainable, float(cfg.train.max_grad_norm))
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                total += float(loss.detach())
                if self.accelerator.is_main_process and step % int(cfg.train.log_every_steps) == 0:
                    print(f"epoch={epoch} step={step} losses={logs}", flush=True)
            if self.accelerator.is_main_process:
                print(f"epoch={epoch} loss={total / max(1, len(loader)):.4f}", flush=True)

        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process:
            final_dir = output_dir / "final"
            final_dir.mkdir(parents=True, exist_ok=True)
            self.accelerator.unwrap_model(llm).save_pretrained(final_dir)
            processor.save_pretrained(final_dir)
            torch.save(
                self.accelerator.unwrap_model(projector).proj.state_dict(),
                final_dir / "fp_proj.pt",
            )
        self.accelerator.wait_for_everyone()
