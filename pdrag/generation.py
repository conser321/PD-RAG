"""vLLM generation and access to the original token IDs for model scoring."""

from dataclasses import dataclass

import torch


@dataclass
class Completion:
    text: str
    prompt_ids: list[int]
    prompt_offsets: list[tuple[int, int]]
    token_ids: list[int]
    logprobs: list[float]


class VLLMGenerator:
    def __init__(self, checkpoint, revision, config, utilization):
        from transformers import AutoTokenizer
        from vllm import LLM

        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, revision=revision, use_fast=True)
        if not self.tokenizer.is_fast:
            raise ValueError("STRT requires a fast tokenizer with offset mappings")
        self.max_tokens = config["max_new_tokens"]
        self.context_window = config["context_window"]
        self.seed = config["seed"]
        self.eos = self.tokenizer.eos_token_id
        self.engine = LLM(
            model=checkpoint, revision=revision, tokenizer_revision=revision, dtype=config["dtype"],
            tensor_parallel_size=1, max_model_len=self.context_window,
            seed=self.seed, gpu_memory_utilization=utilization, enforce_eager=True, disable_log_stats=True,
        )

    def encode(self, text):
        encoded = self.tokenizer(text, return_offsets_mapping=True, add_special_tokens=True)
        keep = self.context_window - self.max_tokens
        return encoded["input_ids"][-keep:], encoded["offset_mapping"][-keep:]

    def greedy(self, prompt, stops):
        from vllm import SamplingParams

        ids, offsets = self.encode(prompt.text)
        params = SamplingParams(
            temperature=0.0, max_tokens=self.max_tokens, logprobs=0, stop=list(stops),
        )
        result = self.engine.generate(
            prompt_token_ids=[ids], sampling_params=params, use_tqdm=False,
        )[0].outputs[0]
        token_ids = list(result.token_ids)
        logprobs = [output[token].logprob for token, output in zip(token_ids, result.logprobs)]
        return Completion(result.text, ids, offsets, token_ids, logprobs)

    def samples(self, prompt, config, stops):
        from vllm import SamplingParams

        ids, _ = self.encode(prompt.text)
        max_tokens = self.max_tokens
        eos = self.eos

        def finish_at_budget(previous_ids, logits):
            if len(previous_ids) == max_tokens - 1:
                logits.fill_(-torch.inf)
                logits[eos] = 0
            return logits

        params = SamplingParams(
            n=config["samples"], temperature=config["temperature"], top_k=config["top_k"],
            top_p=config["top_p"], max_tokens=max_tokens, seed=self.seed,
            stop=list(stops), logits_processors=[finish_at_budget],
        )
        result = self.engine.generate(
            prompt_token_ids=[ids], sampling_params=params, use_tqdm=False,
        )[0]
        samples = []
        for output in result.outputs:
            tokens = list(output.token_ids)
            if tokens and tokens[-1] != eos and output.finish_reason == "stop":
                tokens[-1] = eos
            if not tokens or tokens[-1] != eos:
                raise RuntimeError("Expected an EOS-terminated sample from vLLM")
            samples.append(tokens)
        if len(samples) != config["samples"]:
            raise RuntimeError("Incomplete sampling batch")
        return ids, samples

    def generated_offsets(self, completion):
        previous = 0
        offsets = []
        # Decode incrementally to preserve the generated token boundaries even
        # when concatenating prompt and output would tokenize them differently.
        decoded = self.tokenizer.decode(completion.token_ids, skip_special_tokens=True,
                                        clean_up_tokenization_spaces=False)
        shift = len(completion.text) - len(completion.text.lstrip()) - (len(decoded) - len(decoded.lstrip()))
        for end in range(1, len(completion.token_ids) + 1):
            part = self.tokenizer.decode(completion.token_ids[:end], skip_special_tokens=True,
                                         clean_up_tokenization_spaces=False)
            boundary = min(len(completion.text), max(previous, len(part.rstrip("\ufffd")) + shift))
            offsets.append((previous, boundary))
            previous = boundary
        return offsets
