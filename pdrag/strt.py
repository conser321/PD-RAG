"""Salience-Aware Token-Level Retrieval Triggering (STRT)."""

from dataclasses import dataclass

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

    @property
    def salient_positions(self):
        return [token for token in self.tokens if token.salience > self.threshold]

    def query_tokens(self, *, use_maximum=False):
        if use_maximum:
            return [max(self.tokens, key=lambda token: token.salience)] if self.tokens else []
        positions = self.salient_positions
        if not positions:
            return []
        first = min(token.sentence for token in positions)
        return [token for token in positions if token.sentence == first]


def subsequent_attention(attention):
    # Rows are queries and columns are keys. Only strictly later queries count.
    return attention.tril(diagonal=-1).amax(dim=0)


class STRT:
    def __init__(self, generator, model_scorer, nlp):
        self.generator = generator
        self.model_scorer = model_scorer
        self.nlp = nlp

    def score(self, completion, threshold):
        if not completion.text.strip():
            return Salience([], None, threshold)
        offsets = self.generator.generated_offsets(completion)
        visible = max((index + 1 for index, (start, end) in enumerate(offsets) if start < end), default=0)
        if not visible:
            return Salience([], None, threshold)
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
            if not text or not overlap or all(word.is_stop for _, word in overlap):
                continue
            left = start + len(completion.text[start:end]) - len(completion.text[start:end].lstrip())
            eligible.append(SalientToken(index, text, overlap[0][0], left, left + len(text),
                                         entropy[index], later[index]))
        return Salience(eligible, prefix_attention, threshold)
