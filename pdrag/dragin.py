from dataclasses import dataclass

import torch

from .qrsr import CONTENT_POS


@dataclass(frozen=True)
class RINDResult:
    generated_prefix: str
    hits: list[tuple[int, int]]


def overlapping_positions(offsets, start, end):
    return [position for position, (left, right) in enumerate(offsets)
            if left < right and left < end and right > start]


class DRAGIN:
    def __init__(self, generator, scorer, nlp, singlehop_query_words):
        self.generator = generator
        self.scorer = scorer
        self.nlp = nlp
        self.singlehop_query_words = singlehop_query_words

    def rind(self, completion, threshold):
        offsets = self.generator.generated_offsets(completion)
        visible = max((position + 1 for position, (start, end) in enumerate(offsets) if start < end), default=0)
        if not visible or not completion.text.strip():
            return None
        token_ids = completion.token_ids[:visible]
        _, entropy = self.scorer.attention_and_entropy(completion.prompt_ids, token_ids, visible, with_attention=False)
        entropy = entropy.tolist()
        importance = self.scorer.rind_importance(token_ids).tolist()

        for sentence in self.nlp(completion.text).sents:
            words = []
            for word in sentence:
                positions = overlapping_positions(offsets, word.idx, word.idx + len(word.text))
                if positions and not word.is_space:
                    attention = sum(importance[position] for position in positions)
                    word_entropy = sum(entropy[position] for position in positions) / len(positions)
                    words.append((word, attention, word_entropy))
            total_attention = sum(attention for _, attention, _ in words)
            if not total_attention:
                continue
            hits = [
                (word.idx, word.idx + len(word.text)) for word, attention, word_entropy in words
                if word.pos_ in CONTENT_POS and attention * word_entropy * len(words) / total_attention > threshold
            ]
            if hits:
                return RINDResult(completion.text[:sentence.start_char].strip(), hits)
        return None

    def qfs(self, question, reasoning, completion, rind, limit):
        prefix = " ".join((question, *reasoning)) + "\n"
        text = prefix + completion.text[:rind.hits[-1][1]]
        token_ids, offsets = self.generator.encode(text)
        attention = self.scorer.qfs_attention(token_ids)
        hit_spans = [(len(prefix) + start, len(prefix) + end) for start, end in rind.hits]
        distributions = []
        for start, end in hit_spans:
            positions = overlapping_positions(offsets, start, end)
            if positions and positions[0] > 0:
                first = positions[0]
                rows = attention[[position - 1 for position in positions], :first]
                normalized = rows / rows.sum(dim=1, keepdim=True).clamp_min(torch.finfo(rows.dtype).tiny)
                distributions.append(torch.nn.functional.pad(normalized.mean(dim=0), (0, len(offsets) - first)))
        if not distributions:
            return question
        relevance = torch.stack(distributions).mean(dim=0).tolist()
        candidates = []
        for word in self.nlp(text):
            start, end = word.idx, word.idx + len(word.text)
            if word.pos_ not in CONTENT_POS or any(start < right and end > left for left, right in hit_spans):
                continue
            positions = overlapping_positions(offsets, start, end)
            weight = sum(relevance[position] for position in positions)
            if weight > 0:
                candidates.append((weight, start, word.text))
        count = self.singlehop_query_words if limit is None else limit
        selected = sorted(candidates, key=lambda item: (-item[0], item[1]))[:count]
        return " ".join(word for _, _, word in sorted(selected, key=lambda item: item[1])) or question
