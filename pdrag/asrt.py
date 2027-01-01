"""Aggregated Salience-Based Retrieval Triggering (ASRT)."""

from dataclasses import dataclass
from functools import cached_property
from statistics import median
from unicodedata import category

import torch


@dataclass(frozen=True)
class SalientToken:
    position: int
    text: str
    sentence: int
    start: int
    end: int
    entropy: float
    subsequent_attention: float

    @property
    def salience(self):
        return self.entropy * self.subsequent_attention


@dataclass
class Salience:
    tokens: list[SalientToken]
    attention: torch.Tensor | None
    threshold: float
    m: int = 2
    epsilon: float = 1e-6
    normalize: bool = True

    @cached_property
    def ordered_positions(self):
        return sorted(self.tokens, key=lambda token: (-token.salience, token.position))

    @property
    def salient_positions(self):
        return self.ordered_positions[:self.m]

    @cached_property
    def ordered_scores(self):
        raw = [token.salience for token in self.ordered_positions]
        if not raw or not self.normalize:
            return raw
        center = median(raw)
        scale = median(abs(score - center) for score in raw) + self.epsilon
        return [(score - center) / scale for score in raw]

    def aggregate(self, m=None):
        top = self.ordered_scores[:self.m if m is None else m]
        return sum(top) / len(top) if top else None

    @cached_property
    def step_score(self):
        return self.aggregate()

    @property
    def retrieves(self):
        return self.step_score is not None and self.step_score > self.threshold

    def query_tokens(self, *, use_maximum=False):
        return self.ordered_positions[:1] if use_maximum else self.salient_positions


def subsequent_attention(attention):
    # Rows are queries and columns are keys. Only strictly later queries count.
    return attention.tril(diagonal=-1).amax(dim=0)


class ASRT:
    def __init__(self, generator, model_scorer, nlp, epsilon=1e-6):
        self.generator = generator
        self.model_scorer = model_scorer
        self.nlp = nlp
        self.epsilon = epsilon

    def score(self, completion, threshold, *, m=2, normalize=True):
        if not completion.text.strip():
            return Salience([], None, threshold, m, self.epsilon, normalize)
        offsets = self.generator.generated_offsets(completion)
        visible = max((index + 1 for index, (start, end) in enumerate(offsets) if start < end), default=0)
        if not visible:
            return Salience([], None, threshold, m, self.epsilon, normalize)
        prefix_size = len(completion.prompt_ids)
        attention, entropy = self.model_scorer.attention_and_entropy(
            completion.prompt_ids, completion.token_ids[:visible], visible,
        )
        later = subsequent_attention(attention[prefix_size:, prefix_size:]).tolist()
        entropy = entropy.tolist()
        # QRSR only needs attention from generated tokens onto the prompt.
        prefix_attention = attention[prefix_size:, :prefix_size].cpu()
        parsed = self.nlp(completion.text)
        syntax = [
            (sentence_index, word) for sentence_index, sentence in enumerate(parsed.sents)
            for word in sentence if not word.is_space
        ]
        eligible = []
        for index, (start, end) in enumerate(offsets[:visible]):
            text = completion.text[start:end].strip()
            overlap = [(sentence, word) for sentence, word in syntax
                       if word.idx < end and word.idx + len(word.text) > start]
            if not any(not char.isspace() and not category(char).startswith("P") for char in text):
                continue
            if not overlap or all(word.is_stop or word.is_punct for _, word in overlap):
                continue
            left = start + len(completion.text[start:end]) - len(completion.text[start:end].lstrip())
            eligible.append(SalientToken(index, text, overlap[0][0], left, left + len(text),
                                         entropy[index], later[index]))
        return Salience(eligible, prefix_attention, threshold, m, self.epsilon, normalize)
