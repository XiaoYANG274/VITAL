from __future__ import annotations

import json
import shutil
import string
from collections import defaultdict
from pathlib import Path

import torch
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
from omegaconf import OmegaConf
from peft import PeftModel
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup, set_seed

from vital.data import (
    ActivityNetQADataset,
    BalancedDomainSampler,
    MultiSourceRPPGDataset,
    collate_video_qa_batch,
    collate_vlm_batch,
    format_hr_target,
)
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


def normalize_answer(text: str) -> str:
    text = text.lower().strip().translate(str.maketrans("", "", string.punctuation))
    return " ".join(word for word in text.split() if word not in {"a", "an", "the"})


def detached_phys_embeddings(projector, video_tensor):
    """Expose physiology context to QA without updating the projector."""
    with torch.no_grad():
        return projector(video_tensor)


class MixedStage2Trainer:
    """One-to-one video-QA and source-domain rPPG replay training."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.accelerator = Accelerator(
            mixed_precision=str(cfg.train.mixed_precision),
            gradient_accumulation_steps=int(cfg.train.grad_accum),
            kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)],
        )
        self.device = self.accelerator.device

    @staticmethod
    def _save(accelerator, llm, projector, processor, directory):
        directory = Path(directory)
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True)
        accelerator.unwrap_model(llm).save_pretrained(directory)
        processor.save_pretrained(directory)
        torch.save(
            accelerator.unwrap_model(projector).proj.state_dict(),
            directory / "fp_proj.pt",
        )

    @torch.no_grad()
    def _evaluate_qa(self, llm, projector, injector, processor, backend, loader, epoch, output_dir):
        model = self.accelerator.unwrap_model(llm)
        projection = self.accelerator.unwrap_model(projector)
        model.eval()
        projection.eval()
        rows = []
        for batch in tqdm(
            loader,
            desc=f"ActivityNet validation rank {self.accelerator.process_index}",
            disable=not self.accelerator.is_main_process,
        ):
            inputs = move_inputs_to_device(batch["processor_inputs"], self.device)
            embeddings = projection(batch["video_tensor"].to(self.device))
            prepared = backend.prepare_inputs(model, inputs, embeddings, injector)
            generated = backend.generate(
                model,
                prepared,
                max_new_tokens=int(self.cfg.stage2.qa_eval_max_new_tokens),
            )
            texts = [
                value.strip()
                for value in processor.tokenizer.batch_decode(generated, skip_special_tokens=True)
            ]
            for sample_id, expected, generated_text in zip(
                batch["sample_id"], batch["answer"], texts
            ):
                rows.append(
                    {
                        "sample_id": sample_id,
                        "answer": expected,
                        "generated_text": generated_text,
                        "normalized_exact": normalize_answer(generated_text)
                        == normalize_answer(expected),
                    }
                )

        rank_path = output_dir / (
            f"activitynet_val_epoch_{epoch}_rank{self.accelerator.process_index}.json"
        )
        rank_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        self.accelerator.wait_for_everyone()
        metrics = None
        if self.accelerator.is_main_process:
            merged = {}
            for rank in range(self.accelerator.num_processes):
                shard = json.loads(
                    (output_dir / f"activitynet_val_epoch_{epoch}_rank{rank}.json").read_text(
                        encoding="utf-8"
                    )
                )
                for row in shard:
                    merged[row["sample_id"]] = row
            merged_rows = [merged[key] for key in sorted(merged)]
            total = len(merged_rows)
            metrics = {
                "total": total,
                "normalized_exact_accuracy": (
                    sum(row["normalized_exact"] for row in merged_rows) / total if total else 0.0
                ),
            }
            (output_dir / f"activitynet_val_epoch_{epoch}.json").write_text(
                json.dumps({"metrics": metrics, "results": merged_rows}, indent=2),
                encoding="utf-8",
            )
        self.accelerator.wait_for_everyone()
        model.train()
        projection.train()
        return metrics

    def train(self):
        cfg = self.cfg
        set_seed(int(cfg.seed))
        run_root = Path(cfg.paths.output_root) / cfg.experiment.name
        output_dir = run_root / "stage2"
        output_dir.mkdir(parents=True, exist_ok=True)
        if self.accelerator.is_main_process:
            (output_dir / "resolved_config.yaml").write_text(
                OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8"
            )
        stage1_dir = run_root / "stage1" / "final"
        projector_dir = run_root / "projector" / "final"
        encoder_path = run_root / "factorizephys" / "final" / "encoder.pt"
        required = [
            stage1_dir / "adapter_config.json",
            stage1_dir / "fp_proj.pt",
            projector_dir / "aux_hr_head.pt",
            encoder_path,
            Path(cfg.data.activitynet.train_manifest),
            Path(cfg.data.activitynet.val_manifest),
        ]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError("Missing Stage 2 inputs:\n" + "\n".join(missing))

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
        llm = PeftModel.from_pretrained(llm, stage1_dir, is_trainable=True)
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
        projector.load_projector(str(stage1_dir / "fp_proj.pt"), map_location=self.device)
        aux_head = AuxiliaryHRHead(hidden_size)
        aux_head.load_state_dict(
            torch.load(projector_dir / "aux_hr_head.pt", map_location=self.device, weights_only=True)
        )
        aux_head.eval()
        for parameter in aux_head.parameters():
            parameter.requires_grad = False

        qa_train = ActivityNetQADataset(
            str(cfg.data.activitynet.train_manifest),
            video_frames=int(cfg.data.activitynet.video_frames),
            phys_frames=int(cfg.data.max_frames),
            phys_image_size=int(cfg.data.image_size),
        )
        qa_val_full = ActivityNetQADataset(
            str(cfg.data.activitynet.val_manifest),
            video_frames=int(cfg.data.activitynet.video_frames),
            phys_frames=int(cfg.data.max_frames),
            phys_image_size=int(cfg.data.image_size),
        )
        qa_val = qa_val_full
        if self.accelerator.num_processes > 1:
            qa_val = Subset(
                qa_val_full,
                range(
                    self.accelerator.process_index,
                    len(qa_val_full),
                    self.accelerator.num_processes,
                ),
            )
        rppg = MultiSourceRPPGDataset(
            list(cfg.data.sources),
            max_frames=int(cfg.data.max_frames),
            image_size=int(cfg.data.image_size),
            filter_missing=True,
        )
        rppg_sampler = BalancedDomainSampler(rppg.domain_ids, seed=int(cfg.seed))
        qa_collate = lambda batch, add_answer=True: collate_video_qa_batch(
            batch,
            processor=processor,
            family=family,
            prompt_template=str(cfg.model.qa_prompt),
            phys_token=str(cfg.model.phys_token),
            num_phys_tokens=int(cfg.model.num_phys_tokens),
            num_video_frames=int(cfg.data.activitynet.video_frames),
            add_answer=add_answer,
        )
        rppg_collate = lambda batch: collate_vlm_batch(
            batch,
            processor=processor,
            family=family,
            prompt=str(cfg.model.prompt),
            phys_token=str(cfg.model.phys_token),
            num_phys_tokens=int(cfg.model.num_phys_tokens),
            add_answer=True,
            use_video=True,
            num_video_frames=int(cfg.data.vlm_num_frames),
        )
        qa_loader = DataLoader(
            qa_train,
            batch_size=int(cfg.train.qa_batch_size),
            shuffle=True,
            num_workers=int(cfg.train.num_workers),
            collate_fn=qa_collate,
        )
        rppg_loader = DataLoader(
            rppg,
            batch_size=int(cfg.train.rppg_batch_size),
            sampler=rppg_sampler,
            num_workers=int(cfg.train.num_workers),
            collate_fn=rppg_collate,
        )
        qa_val_loader = DataLoader(
            qa_val,
            batch_size=int(cfg.train.eval_batch_size),
            shuffle=False,
            num_workers=int(cfg.train.num_workers),
            collate_fn=lambda batch: qa_collate(batch, add_answer=False),
        )

        loss_registry = build_loss_registry(cfg.losses)
        digit_ids = get_digit_token_ids(processor.tokenizer)
        trainable = [parameter for parameter in llm.parameters() if parameter.requires_grad]
        trainable += list(projector.proj.parameters())
        optimizer = torch.optim.AdamW(
            trainable, lr=float(cfg.train.lr), weight_decay=float(cfg.train.weight_decay)
        )
        total_steps = max(1, len(qa_loader) * int(cfg.train.epochs))
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(float(cfg.train.warmup_ratio) * total_steps),
            num_training_steps=total_steps,
        )
        llm, projector, aux_head, optimizer, scheduler, qa_loader, rppg_loader = (
            self.accelerator.prepare(
                llm, projector, aux_head, optimizer, scheduler, qa_loader, rppg_loader
            )
        )

        best_accuracy = -1.0
        for epoch in range(1, int(cfg.train.epochs) + 1):
            rppg_sampler.set_epoch(epoch)
            llm.train()
            projector.train()
            aux_head.eval()
            rppg_iterator = iter(rppg_loader)
            for step, qa_batch in enumerate(
                tqdm(qa_loader, desc=f"Stage2 {epoch}", disable=not self.accelerator.is_main_process)
            ):
                try:
                    rppg_batch = next(rppg_iterator)
                except StopIteration:
                    rppg_iterator = iter(rppg_loader)
                    rppg_batch = next(rppg_iterator)

                with self.accelerator.accumulate(llm, projector):
                    qa_inputs = move_inputs_to_device(qa_batch["processor_inputs"], self.device)
                    qa_embeddings = detached_phys_embeddings(
                        projector, qa_batch["video_tensor"].to(self.device)
                    )
                    qa_prepared = backend.prepare_inputs(llm, qa_inputs, qa_embeddings, injector)
                    qa_labels = build_labels_for_answer(
                        qa_inputs, qa_batch["label_ids"], processor.tokenizer, self.device
                    )
                    qa_loss = backend.forward(llm, qa_prepared, qa_labels).loss

                    inputs = move_inputs_to_device(rppg_batch["processor_inputs"], self.device)
                    embeddings = projector(rppg_batch["video_tensor"].to(self.device))
                    prepared = backend.prepare_inputs(llm, inputs, embeddings, injector)
                    labels = build_labels_for_answer(
                        inputs, rppg_batch["label_ids"], processor.tokenizer, self.device
                    )
                    numeric_strings = [
                        format_hr_target(value) for value in rppg_batch["gt_hr"].tolist()
                    ]
                    spans, mask = build_numeric_ntl_targets(
                        labels,
                        rppg_batch["label_ids"],
                        numeric_strings,
                        processor.tokenizer,
                        self.device,
                    )
                    outputs = backend.forward(llm, prepared, labels)
                    pred_hr = aux_head(embeddings)
                    rppg_loss, logs = loss_registry.compute(
                        {
                            "text_ce": outputs.loss,
                            "phys_pred_hr": pred_hr,
                            "lm_logits": outputs.logits,
                            "labels": labels,
                            "digit_token_ids": digit_ids,
                            "numeric_strings": numeric_strings,
                            "numeric_token_spans": spans,
                            "numeric_loss_mask": mask,
                            "gt_hr": rppg_batch["gt_hr"].to(self.device),
                            "domain_id": rppg_batch["domain_id"].to(self.device),
                            "phys_features": embeddings,
                        }
                    )
                    combined = (
                        float(cfg.stage2.qa_weight) * qa_loss
                        + float(cfg.stage2.rppg_weight) * rppg_loss
                    )
                    self.accelerator.backward(combined)
                    if self.accelerator.sync_gradients:
                        self.accelerator.clip_grad_norm_(trainable, float(cfg.train.max_grad_norm))
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                if self.accelerator.is_main_process and step % int(cfg.train.log_every_steps) == 0:
                    print(
                        f"epoch={epoch} step={step} qa_text_ce={qa_loss.item():.4f} "
                        f"rppg={logs} total={combined.item():.4f}",
                        flush=True,
                    )

            metrics = self._evaluate_qa(
                llm, projector, injector, processor, backend, qa_val_loader, epoch, output_dir
            )
            if self.accelerator.is_main_process and metrics is not None:
                accuracy = float(metrics["normalized_exact_accuracy"])
                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    self._save(
                        self.accelerator,
                        llm,
                        projector,
                        processor,
                        output_dir / "best_activitynet",
                    )
                    (output_dir / "best_activitynet_metrics.json").write_text(
                        json.dumps({"epoch": epoch, "metrics": metrics}, indent=2),
                        encoding="utf-8",
                    )
            self.accelerator.wait_for_everyone()

        if self.accelerator.is_main_process:
            self._save(
                self.accelerator, llm, projector, processor, output_dir / "final"
            )
        self.accelerator.wait_for_everyone()
