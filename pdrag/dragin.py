from dataclasses import dataclass

import torch

from .qrsr import CONTENT_POS


@dataclass(frozen=True)
class TokenGroup:
    first: int
    last: int
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class RINDResult:
    generated_prefix: str
    hits: list[tuple[int, int]]
    sentence_end: int


class DRAGIN:
    def __init__(self, generator, scorer, nlp, singlehop_query_words):
        self.generator = generator
        self.scorer = scorer
        self.nlp = nlp
        self.singlehop_query_words = singlehop_query_words

    def token_groups(self, token_ids, offsets, text):
        tokenizer = self.generator.tokenizer
        symbols = tokenizer.convert_ids_to_tokens(token_ids)
        boundaries = [0]
        for index, symbol in enumerate(symbols[1:], 1):
            start, end = offsets[index]
            if symbol.startswith(("\u2581", "\u0120")) or "\n" in text[start:end] or (
                token_ids[index - 1] == tokenizer.eos_token_id
            ):
                boundaries.append(index)
        boundaries.append(len(token_ids))
        groups = []
        for first, last in zip(boundaries, boundaries[1:]):
            spans = [(left, right) for left, right in offsets[first:last] if right > left]
            if not spans:
                continue
            left, right = spans[0][0], spans[-1][1]
            raw = text[left:right]
            word = raw.strip()
            if word:
                start = left + len(raw) - len(raw.lstrip())
                groups.append(TokenGroup(first, last, start, start + len(word), word))
        return groups

    def rind(self, completion, threshold):
        offsets = self.generator.generated_offsets(completion)
        visible = max((position + 1 for position, (start, end) in enumerate(offsets) if start < end), default=0)
        if not visible or not completion.text.strip():
            return None
        token_ids = completion.token_ids[:visible]
        groups = self.token_groups(token_ids, offsets[:visible], completion.text)
        _, entropy = self.scorer.attention_and_entropy(completion.prompt_ids, token_ids, visible, with_attention=False)
        entropy = entropy.tolist()
        importance = self.scorer.rind_importance(token_ids).tolist()

        for sentence in self.nlp(completion.text).sents:
            content_words = {word.text for word in sentence if word.pos_ in CONTENT_POS}
            sentence_groups = [group for group in groups if sentence.start_char <= group.start < sentence.end_char]
            weights = [sum(importance[group.first:group.last]) for group in sentence_groups]
            total = sum(weights)
            if not total:
                continue
            hits = []
            for group, weight in zip(sentence_groups, weights):
                word_entropy = sum(entropy[group.first:group.last]) / (group.last - group.first)
                score = weight * word_entropy * len(sentence_groups) / total
                if score > threshold and any(word in group.text for word in content_words):
                    hits.append((group.start, group.end))
            if hits:
                return RINDResult(completion.text[:sentence.start_char].strip(), hits, sentence.end_char)
        return None

    def qfs(self, question, reasoning, completion, rind, limit):
        prefix = " ".join((question, *reasoning)) + " "
        text = prefix + completion.text[:rind.sentence_end]
        token_ids, offsets = self.generator.encode(text)
        groups = self.token_groups(token_ids, offsets, text)
        hit_spans = [(len(prefix) + start, len(prefix) + end) for start, end in rind.hits]
        hits = {index for index, group in enumerate(groups)
                if any(group.start < end and group.end > start for start, end in hit_spans)}
        if not hits:
            return question
        attention = self.scorer.qfs_attention(token_ids)
        distributions = []
        for hit in sorted(hits):
            group = groups[hit]
            if group.first == 0:
                continue
            rows = attention[group.first - 1:group.last - 1, :group.first]
            totals = rows.sum(dim=1, keepdim=True).clamp_min(torch.finfo(rows.dtype).tiny)
            relevance = (rows / totals).mean(dim=0)
            distributions.append(torch.nn.functional.pad(relevance, (0, len(token_ids) - group.first)))
        if not distributions:
            return question
        relevance = torch.stack(distributions).mean(dim=0).tolist()
        content_words = {word.text for word in self.nlp(text) if word.pos_ in CONTENT_POS}
        candidates = []
        for index, group in enumerate(groups):
            if index in hits or not any(word in group.text for word in content_words):
                continue
            weight = sum(relevance[group.first:group.last])
            candidates.append((weight, index))
        count = self.singlehop_query_words if limit is None else limit
        selected = sorted(candidates, key=lambda item: (-item[0], item[1]))[:count]
        return " ".join(groups[index].text for _, index in sorted(selected, key=lambda item: item[1])) or question
