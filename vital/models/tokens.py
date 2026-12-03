import torch


class PhysTokenInjector:
    def __init__(self, phys_token: str = "<|phys_pad|>"):
        self.phys_token = phys_token
        self.phys_token_id = None

    def add_token_to_tokenizer(self, processor):
        """Add the physiology token without requiring model weights."""
        tokenizer = processor.tokenizer
        special_tokens = list(
            getattr(tokenizer, "additional_special_tokens", None)
            or getattr(tokenizer, "extra_special_tokens", None)
            or []
        )
        if self.phys_token not in special_tokens:
            special_tokens.append(self.phys_token)
        added = tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})
        token_id = tokenizer.convert_tokens_to_ids(self.phys_token)
        if token_id == tokenizer.unk_token_id:
            raise ValueError(f"{self.phys_token} was not added as a valid tokenizer token")
        self.phys_token_id = token_id
        return token_id, added

    def add_token(self, processor, model, resize_token_embeddings=None):
        token_id, added = self.add_token_to_tokenizer(processor)
        if added > 0:
            if resize_token_embeddings is None:
                model.resize_token_embeddings(len(processor.tokenizer))
            else:
                resize_token_embeddings(model, len(processor.tokenizer))
        return token_id

    def build_inputs_embeds(self, inputs, phys_embeds, llm_model, device):
        if self.phys_token_id is None:
            raise ValueError("Call add_token() before build_inputs_embeds().")
        input_ids = inputs["input_ids"].to(device)
        base_model = llm_model.module if hasattr(llm_model, "module") else llm_model
        inputs_embeds = base_model.get_input_embeddings()(input_ids).clone()
        return self.inject_into_embeddings(input_ids, inputs_embeds, phys_embeds)

    def inject_into_embeddings(self, input_ids, inputs_embeds, phys_embeds):
        """Replace physiological placeholders in precomputed text/multimodal embeddings."""
        if self.phys_token_id is None:
            raise ValueError("Call add_token() before inject_into_embeddings().")
        phys_mask = input_ids == self.phys_token_id

        for batch_idx in range(input_ids.shape[0]):
            n_phys = phys_mask[batch_idx].sum().item()
            if n_phys == 0:
                raise ValueError("No physiological token found in the tokenized prompt")
            feats = phys_embeds[batch_idx : batch_idx + 1].permute(0, 2, 1)
            feats = torch.nn.functional.adaptive_avg_pool1d(feats, n_phys)
            inputs_embeds[batch_idx, phys_mask[batch_idx]] = feats.squeeze(0).permute(1, 0).to(inputs_embeds.dtype)
        return inputs_embeds


def build_labels_for_answer(inputs, label_ids, tokenizer, device):
    labels = torch.full(
        inputs["input_ids"].shape,
        -100,
        dtype=torch.long,
        device=device,
    )
    input_ids_cpu = inputs["input_ids"].cpu()
    for batch_idx in range(input_ids_cpu.shape[0]):
        answer_tokens = label_ids[batch_idx]
        answer_len = (answer_tokens != tokenizer.pad_token_id).sum().item()
        answer_token_ids = answer_tokens[:answer_len].cpu()
        seq = input_ids_cpu[batch_idx]

        def find_answer(candidate):
            for pos in range(len(seq) - len(candidate), -1, -1):
                if (seq[pos : pos + len(candidate)] == candidate).all():
                    return pos
            return None

        pos = find_answer(answer_token_ids)
        while pos is None and len(answer_token_ids) > 1:
            decoded_prefix = tokenizer.decode(
                [int(answer_token_ids[0])],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            if decoded_prefix.strip():
                break
            answer_token_ids = answer_token_ids[1:]
            pos = find_answer(answer_token_ids)

        if pos is None:
            raise ValueError(
                f"Could not locate answer tokens in processor input for batch index {batch_idx}"
            )
        labels[batch_idx, pos : pos + len(answer_token_ids)] = answer_token_ids.to(
            device=device,
            dtype=torch.long,
        )
    return labels
