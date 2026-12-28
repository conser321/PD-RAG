"""Hugging Face forward passes for last-layer attention and EOS representations."""

from contextlib import contextmanager
from types import MethodType

import torch


class ModelScorer:
    def __init__(self, checkpoint, revision, dtype, device, pad_id):
        from transformers import AutoModelForCausalLM

        self.device = torch.device(device)
        self.model = AutoModelForCausalLM.from_pretrained(
            checkpoint, revision=revision, torch_dtype=getattr(torch, dtype),
            low_cpu_mem_usage=True, attn_implementation="eager",
        ).to(device).eval()
        self.layers = self.model.model.layers
        self.pad_id = pad_id

        # Transformers 4.40 returns an attention matrix for every layer if
        # requested. Only retain the final matrix to limit peak memory use.
        for layer in self.layers[:-1]:
            forward = layer.forward

            def discard_attention(_layer, *args, _forward=forward, **kwargs):
                if kwargs.get("output_attentions", False):
                    kwargs["output_attentions"] = False
                    result = _forward(*args, **kwargs)
                    return (result[0], None, *result[1:])
                return _forward(*args, **kwargs)

            layer.forward = MethodType(discard_attention, layer)

    def attention_output(self, token_ids, *, with_attention=True):
        ids = torch.tensor([token_ids], device=self.device)
        return self.model.model(input_ids=ids, output_attentions=with_attention, use_cache=False)

    @torch.inference_mode()
    def rind_importance(self, token_ids):
        attention = self.attention_output(token_ids).attentions[-1][0]
        return attention.amax(dim=1).mean(dim=0, dtype=torch.float32)

    @torch.inference_mode()
    def qfs_attention(self, token_ids):
        return self.attention_output(token_ids).attentions[-1][0].mean(dim=0, dtype=torch.float32)

    @torch.inference_mode()
    def attention_and_entropy(self, prompt_ids, output_ids, visible_count, *, with_attention=True):
        output = self.attention_output(prompt_ids + output_ids, with_attention=with_attention)
        attention = output.attentions[-1][0].mean(dim=0, dtype=torch.float32) if with_attention else None
        start = len(prompt_ids) - 1
        states = output.last_hidden_state[0, start:start + visible_count]
        logits = self.model.lm_head(states).float()
        probabilities = logits.log_softmax(dim=-1)
        entropy = -(probabilities.exp() * probabilities).sum(dim=-1)
        return attention, entropy

    @contextmanager
    def eos_hook(self, row_ids, last_tokens, vectors):
        midpoint = len(self.layers) // 2
        if midpoint < 1:
            raise ValueError("GRSS needs a backbone with at least two decoder layers")

        def collect(_layer, _args, output):
            vectors.append(output[0][row_ids, last_tokens].float().cpu())

        hook = self.layers[midpoint - 1].register_forward_hook(collect)
        try:
            yield
        finally:
            hook.remove()

    @torch.inference_mode()
    def sample_features(self, prompt_ids, samples, *, energy):
        sequences = [prompt_ids + sample for sample in samples]
        width = max(map(len, sequences))
        lengths = torch.tensor([len(seq) for seq in sequences], device=self.device)
        input_ids = torch.tensor(
            [seq + [self.pad_id] * (width - len(seq)) for seq in sequences], device=self.device,
        )
        attention_mask = torch.arange(width, device=self.device)[None, :] < lengths[:, None]
        rows = torch.arange(len(samples), device=self.device)
        if energy:
            result = self.model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            start = len(prompt_ids) - 1
            values = []
            for row, sample in enumerate(samples):
                states = result.last_hidden_state[row, start:start + len(sample)]
                logits = self.model.lm_head(states).float()
                values.append((-torch.logsumexp(logits, dim=-1)).mean().cpu())
            return torch.stack(values)
        vectors = []
        with self.eos_hook(rows, lengths - 1, vectors):
            self.model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        return vectors[0]
