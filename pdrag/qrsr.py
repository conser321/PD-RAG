"""Cascaded Refinement via Query Reformulation and Semantic Reranking (QRSR)."""

import torch


CONTENT_POS = {"NOUN", "ADJ", "VERB", "PROPN", "NUM"}
IRRELEVANT = {"answer", "question", "context", "format", "same", "before", "therefore", "thus"}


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
            for word in self.nlp(prompt.text[start:end]):
                if word.is_stop or word.is_space or word.pos_ not in CONTENT_POS:
                    continue
                position = start + word.idx
                subwords = [score for (left, right), score in zip(completion.prompt_offsets, relevance)
                            if right > left and left < position + len(word.text) and right > position]
                if subwords:
                    candidates.append((sum(subwords) / len(subwords), position, word.text))
        selected = []
        seen = set()
        for _, position, text in sorted(candidates, key=lambda item: (-item[0], item[1])):
            key = text.casefold()
            if key in seen or key in IRRELEVANT or not any(char.isalnum() for char in text):
                continue
            seen.add(key)
            selected.append((position, text))
            if len(selected) == limit:
                break
        if selected:
            return " ".join(text for _, text in sorted(selected))

        parts = []
        end = -1
        for hit in hits:
            if not any(char.isalnum() for char in hit.text):
                continue
            if parts and end == hit.start:
                parts[-1] += hit.text
            else:
                parts.append(hit.text)
            end = hit.end
        return " ".join(parts) or question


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
    def rank(self, query, documents, count):
        scores = []
        for start in range(0, len(documents), self.batch_size):
            batch = documents[start:start + self.batch_size]
            inputs = self.tokenizer(
                [query] * len(batch), [doc.text for doc in batch],
                padding=True, truncation=True, max_length=self.max_length, return_tensors="pt",
            ).to(self.device)
            scores.extend(self.model(**inputs).logits.flatten().tolist())
        indices = sorted(range(len(documents)), key=lambda index: -scores[index])
        return [documents[index] for index in indices[:count]]
