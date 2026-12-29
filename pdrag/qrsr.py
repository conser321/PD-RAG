"""Cascaded Refinement via Query Reformulation and Semantic Reranking (QRSR)."""

import torch


CONTENT_POS = {"NOUN", "ADJ", "VERB", "PROPN", "NUM"}
IRRELEVANT = {"answer", "question", "context", "format", "same", "before", "therefore", "thus"}


def join_token_spans(spans):
    parts = []
    previous_end = -1
    for start, end, token in sorted(spans):
        if parts and previous_end == start:
            parts[-1] += token
        else:
            parts.append(token)
        previous_end = end
    return " ".join(parts)


class QRSR:
    def __init__(self, nlp):
        self.nlp = nlp

    def reformulate(self, prompt, completion, salience, limit, question, *, use_maximum=False):
        hits = salience.query_tokens(use_maximum=use_maximum)
        if not hits:
            return question
        relevance = salience.attention[[hit.position for hit in hits]].mean(dim=0).tolist()
        candidates = []
        for start, end in prompt.prefix_spans:
            words = self.nlp(prompt.text[start:end])
            eligible = [
                (start + word.idx, start + word.idx + len(word.text))
                for word in words if not word.is_stop and not word.is_space and word.pos_ in CONTENT_POS
                and word.text.casefold() not in IRRELEVANT
            ]
            for (left, right), score in zip(completion.prompt_offsets, relevance):
                left, right = max(left, start), min(right, end)
                if left >= right:
                    continue
                if not any(left < word_end and right > word_start for word_start, word_end in eligible):
                    continue
                raw = prompt.text[left:right]
                token = raw.strip()
                if token.casefold() not in IRRELEVANT and any(char.isalnum() for char in token):
                    token_start = left + len(raw) - len(raw.lstrip())
                    candidates.append((score, token_start, token_start + len(token), token))
        selected = []
        seen = set()
        for _, start, end, text in sorted(candidates, key=lambda item: (-item[0], item[1])):
            if text.casefold() in seen:
                continue
            seen.add(text.casefold())
            selected.append((start, end, text))
            if len(selected) == limit:
                break
        if selected:
            return join_token_spans(selected)

        fallback = join_token_spans((hit.start, hit.end, hit.text) for hit in hits)
        return fallback if any(char.isalnum() for char in fallback) else question


class SemanticReranker:
    def __init__(self, name, revision, device, config):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = torch.device(device)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            name, revision=revision, torch_dtype=torch.float16 if self.device.type == "cuda" else torch.float32,
        ).to(device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        self.max_length = config["reranker_max_length"]
        self.batch_size = config["reranker_batch_size"]

    @torch.inference_mode()
    def rank(self, query, documents, count, *, ranking_trace=None):
        scores = []
        for start in range(0, len(documents), self.batch_size):
            batch = documents[start:start + self.batch_size]
            inputs = self.tokenizer(
                [query] * len(batch), [doc.text for doc in batch],
                padding=True, truncation=True, max_length=self.max_length, return_tensors="pt",
            ).to(self.device)
            scores.extend(self.model(**inputs).logits.flatten().tolist())
        indices = sorted(range(len(documents)), key=lambda index: -scores[index])
        if ranking_trace is not None:
            probabilities = torch.tensor(scores).sigmoid().tolist()
            ranking_trace.extend({"document_id": documents[index].id, "bge_score": probabilities[index]}
                                 for index in indices)
        return [documents[index] for index in indices[:count]]
