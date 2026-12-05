# VITAL

Research code for **Why Do VLMs Fail at Remote Physiological Measurement? Rethinking with Physiological Grounding and Numerical Alignment** (AAAI 2027).

**Paper and supplementary material:** The arXiv version of our paper and its supplementary material are available at [arXiv:2610.19052](https://arxiv.org/abs/2610.19052).

VITAL is a research codebase for physiology-aware video-language models. It learns heart-rate generation from facial videos through FactorizePhys features, physiological tokens, and mixed video-QA replay, and includes a standalone target-domain evaluator.

> **License status:** this repository intentionally does not include a project license yet. Public availability does not grant permission to copy, modify, or redistribute the VITAL source. Third-party dependencies retain their own licenses.

## Training pipeline

1. **PhysEncoder preparation (FactorizePhys):** initialize from a source-domain PPG-prediction checkpoint, then jointly fine-tune the encoder and a new HR regression head. **Train an rPPG model that directly predicts scalar HR before proceeding to VITAL alignment.** Waveform supervision is retained during this step.
2. **Projector pretraining:** freeze the encoder from this HR-trained rPPG model and map its features to the selected VLM hidden size.
3. **Stage 1:** physiology-only LoRA alignment; native VLM video tokens are disabled.
4. **Stage 2:** one ActivityNet-QA batch and one source-domain rPPG batch are mixed at every step.
5. **Target evaluation:** the held-out domain is loaded only by the standalone evaluator.

The four rPPG losses are

\[
L = 1.0L_{\mathrm{text\_ce}} + 0.1L_{aux} + 0.5L_{PV} + 0.1L_{ord}.
\]

- `text_ce`: Text Cross-Entropy.
- `l_aux` / \(L_{aux}\): HR Auxiliary-Head Supervision.
- `l_pv` / \(L_{PV}\): Place-Value-Aware Numerical Supervision.
- `l_ord` / \(L_{ord}\): Cross-Sample Ordinal Supervision.

## Installation

Create an environment with Python 3.10 or newer, then install VITAL:

```bash
pip install -e .
```

FactorizePhys is loaded from the official rPPG-Toolbox and is not redistributed here:

```bash
mkdir -p third_party
git clone https://github.com/ubicomplab/rPPG-Toolbox.git third_party/rPPG-Toolbox
git -C third_party/rPPG-Toolbox checkout b7500b848f84ad7f86e277b4612563b69f4f88f9
export FACTORIZYPHYS_ROOT="$PWD/third_party/rPPG-Toolbox"
```

rPPG-Toolbox uses the Responsible AI Source Code License 1.1. Review its restrictions before use. VITAL does not require LLaMA-Factory; VLMs are loaded through Transformers and PEFT.

Set the data and output roots:

```bash
export VITAL_DATA_ROOT=/path/to/processed_rppg
export ACTIVITYNET_QA_ROOT=/path/to/ActivityNet-QA
export VITAL_OUTPUT_ROOT=/path/to/outputs
```

The rPPG root should contain `PURE_processed`, `UBFC_processed`, `BUAA_processed`, and `VIPL_processed`, each with `dataset_info.json`.

Each rPPG manifest is a JSON list. A row must contain `video_pt_path` (or `video_path`) and either inline `hr`/`ppg` labels or `label_json_path` pointing to them. Video tensors must have shape `[T,H,W,C]`.

ActivityNet manifests are JSONL files at `manifests/train.jsonl` and `manifests/val.jsonl`, with `video_path`, `question`, `answer`, `question_id`, and optional `question_type`.

## Domain-generalization configs

| Config | Source domains | Held-out target |
|---|---|---|
| `target_pure` | UBFC, BUAA, VIPL | PURE |
| `target_ubfc` | PURE, BUAA, VIPL | UBFC |
| `target_buaa` | PURE, UBFC, VIPL | BUAA |
| `target_vipl` | PURE, UBFC, BUAA | VIPL |

Target samples and labels are never loaded by a trainer. FactorizePhys, projector, and Stage 1 use fixed schedules. Stage 2 may select `best_activitynet` using only ActivityNet-QA validation accuracy.

## PhysEncoder preparation (FactorizePhys)

> **Important: train and subsequently use an HR-capable rPPG model as the PhysEncoder.** For this workflow, the rPPG model must be trained to directly output scalar HR values and support standalone HR evaluation before projector and VLM alignment. A PPG-only checkpoint serves as initialization; complete HR-supervised adaptation and use the resulting encoder in all subsequent stages. Verify HR prediction capability using source-domain validation data, without using the held-out target for model selection.

We recommend starting from FactorizePhys weights pretrained to predict PPG waveforms, then continuing training with an HR regression head so that the model can directly output a scalar HR estimate. Both waveform pretraining and subsequent HR adaptation should use only the source domains of the current split, excluding the held-out target domain.

Set `factorizephys.init_checkpoint` to the PPG model checkpoint. The training script loads these weights into FactorizePhys before creating a new HR head and jointly optimizing the encoder and head. The current HR head maps the predicted waveform to HR; training retains the waveform loss alongside HR supervision.

After training, retain `factorizephys/final/encoder.pt` and `hr_head.pt` from the same run for standalone HR evaluation. Projector pretraining, Stage 1, and Stage 2 use this HR-trained `encoder.pt` to extract physiological features. They do not use the original PPG initialization checkpoint in its place.

Use a checkpoint with the same FactorizePhys architecture and settings, including `factorizephys.use_fsam` and the frame count. Loading is strict so incompatible weights are reported. Raw state dictionaries and checkpoints containing `state_dict` or `model_state_dict` are supported, including `module.`-prefixed keys. If `init_checkpoint` is omitted or set to `null`, training starts from scratch.

## Run one complete split

Use the same `data` and `model` override in projector pretraining, Stage 1, Stage 2, and evaluation because the projector dimension depends on the VLM.

```bash
accelerate launch --num_processes 2 scripts/train_factorizephys.py \
  data=target_pure \
  factorizephys.init_checkpoint=/path/to/source_only_ppg_checkpoint.pth

accelerate launch --num_processes 2 scripts/pretrain_projector.py \
  data=target_pure model=qwen3_vl_4b

accelerate launch --num_processes 2 scripts/train_stage1.py \
  data=target_pure model=qwen3_vl_4b

accelerate launch --num_processes 2 scripts/train_stage2.py \
  data=target_pure model=qwen3_vl_4b

python scripts/evaluate_target.py \
  data=target_pure model=qwen3_vl_4b eval.stage=stage2
```

Evaluation stages are `factorizephys`, `projector`, `stage1`, and `stage2`. Set `eval.stage2_checkpoint=best_activitynet` to evaluate the ActivityNet-selected Stage 2 checkpoint; the default is `final`.

## VLM backends

The default is Qwen3-VL-4B. Available model configs are:

- `qwen3_vl_2b`
- `qwen3_vl_4b`
- `qwen3_vl_8b`
- `llava_next_video_7b`
- `minicpm_v4`

All bundled model configs use 20 physiological tokens by default. Override this with `model.num_phys_tokens=<count>` when needed.

A local model directory or different Hugging Face model ID can be supplied with `model.path=/path/or/model-id`. New families implement the `VLMBackend` contract in `vital/models/vlm_backends.py`: loading, tokenizer preparation, hidden-size discovery, multimodal input preparation, forward, generation, and LoRA exclusion.

## Checkpoints

A split writes only runtime artifacts under:

```text
outputs/target_<domain>/
  factorizephys/final/{encoder.pt,hr_head.pt}
  projector/final/{fp_proj.pt,aux_hr_head.pt}
  stage1/final/{adapter files,processor files,fp_proj.pt}
  stage2/{final,best_activitynet}/
  evaluation/
```

Outputs, model weights, logs, videos, and datasets are excluded by `.gitignore`.

## Testing

```bash
pytest -q
python -m compileall vital scripts
```

The tests do not download base models or datasets.
