"""Inference over the reasoning cache R and the knowledge cache K."""

from contextlib import contextmanager
from dataclasses import dataclass
import math
import time

from .prompts import ANSWER_CUE, CUE, FINAL_CUE, Prompt, STOPS, extract_answer
from .retrieval import Document


@dataclass
class StageTimes:
    trigger: float = 0.0
    evidence: float = 0.0
    final: float = 0.0

    @contextmanager
    def measure(self, stage):
        start = time.perf_counter()
        try:
            yield
        finally:
            setattr(self, stage, getattr(self, stage) + time.perf_counter() - start)


class PDRAG:
    def __init__(self, generator, strt, qrsr, grss, retriever, reranker, prompts, settings, config, policy, *, dragin=None):
        self.generator = generator
        self.strt = strt
        self.qrsr = qrsr
        self.grss = grss
        self.retriever = retriever
        self.reranker = reranker
        self.prompts = prompts
        self.settings = settings
        self.retrieval = config["retrieval"]
        self.reference = config["reference"]
        self.policy = policy
        self.dragin = dragin

    @staticmethod
    def add_evidence(knowledge, documents):
        ids = {doc.id for doc in knowledge}
        texts = {" ".join(doc.text.casefold().split()) for doc in knowledge}
        for doc in documents:
            normalized = " ".join(doc.text.casefold().split())
            if normalized and doc.id not in ids and normalized not in texts:
                knowledge.append(doc)
                ids.add(doc.id)
                texts.add(normalized)

    def trigger(self, prompt, draft):
        mode = self.policy.trigger
        if mode == "rind":
            rind = self.dragin.rind(draft, self.settings["threshold"])
            return bool(rind), rind
        salience = None
        if mode != "dispersion":
            salience = self.strt.score(draft, self.settings["threshold"])
        if mode == "dispersion":
            score = self.grss.score(prompt)
            return (not draft.text.strip()) or score > self.reference["dispersion_threshold"], salience
        return mode == "always" or bool(salience.salient_positions), salience

    def comparison_query(self, question, reasoning, draft):
        nlp = self.qrsr.nlp
        offsets = self.generator.generated_offsets(draft)
        sentences = list(nlp(draft.text).sents)
        if sentences:
            words = []
            for word in sentences[-1]:
                probabilities = [
                    probability for (start, end), probability in zip(offsets, draft.logprobs)
                    if end > start and end > word.idx and start < word.idx + len(word.text)
                ]
                if word.text in question or (reasoning and word.text in reasoning[-1]) or (
                    probabilities and 1 - math.exp(min(0.0, min(probabilities))) <= self.reference["token_uncertainty_max"]
                ):
                    words.append(word.text)
            candidate = " ".join(words)
        else:
            candidate = ""

        def filter_words(text):
            return " ".join(
                word.text for word in nlp(text)
                if word.pos_ in {"NOUN", "ADJ", "VERB", "PROPN", "NUM", "ADV"}
                and word.text.casefold() not in {"thus", "answer", "is", "so"}
            )

        return filter_words(candidate) or filter_words(question) or question

    def query(self, question, reasoning, prompt, draft, salience):
        mode = self.policy.query
        limit = self.settings["prefix_tokens"]
        if mode == "qfs":
            return self.dragin.qfs(question, reasoning, draft, salience, limit)
        if limit is None and mode == "maximum":
            limit = self.reference["simple_prefix_tokens"]
        if limit is None or mode == "original":
            return question
        if mode == "reference":
            return self.comparison_query(question, reasoning, draft)
        if salience is None:
            salience = self.strt.score(draft, self.settings["threshold"])
        highest = mode == "maximum" or (self.policy.trigger == "always" and not salience.salient_positions)
        return self.qrsr.reformulate(prompt, draft, salience, limit, question, use_maximum=highest)

    def candidate(self, prompt, *, cue_in_prompt=False):
        completion = self.generator.greedy(prompt, STOPS if not cue_in_prompt else ("\n", *STOPS))
        answer = extract_answer(completion.text, cue_in_prompt=cue_in_prompt)
        if not answer:
            retry = Prompt(f"{prompt.text}{completion.text.rstrip()}\n{CUE}")
            answer = extract_answer(self.generator.greedy(retry, ("\n", *STOPS)).text, cue_in_prompt=True)
        return answer

    def evidence(self, question, reasoning, knowledge, query):
        rank_mode = self.policy.ranking
        simple = self.settings["rounds"] == 1
        if self.policy.reference and simple and self.policy.query != "maximum":
            if not question.contexts:
                raise ValueError(f"{question.qid}: reference experiment requires the benchmark's top-10 contexts")
            documents = [Document(doc_id, text.strip()) for doc_id, text in question.contexts if text.strip()]
            documents = documents[:self.retrieval["recall"]]
        else:
            count = self.retrieval["recall"]
            if rank_mode == "dispersion":
                count = self.reference["multihop_recall"]
            documents = self.retriever.search(query, count)
        if not documents:
            return [], None
        if rank_mode == "semantic":
            qrsr_query = self.policy.query == "maximum" or (self.policy.query == "attention" and not simple)
            rerank_query = query
            if self.policy.joint_query and (qrsr_query or query != question.text):
                rerank_query = f"{question.text} {query}"
            documents = self.reranker.rank(rerank_query, documents, self.retrieval["retain"])
        elif rank_mode == "dispersion":
            known = {doc.id for doc in knowledge}
            ranked = []
            for doc in documents:
                if doc.id in known:
                    continue
                if simple:
                    prompt = self.prompts.from_knowledge(question.text, [doc])
                    ranked.append((self.grss.score(prompt), doc, self.candidate(prompt)))
                else:
                    prompt = self.prompts.step(question.text, reasoning, [*knowledge, doc])
                    completion = self.generator.greedy(prompt, STOPS)
                    if completion.text.strip():
                        ranked.append((self.grss.score(prompt), doc, completion.text.strip()))
            if not ranked:
                return [], None
            _, document, step = min(ranked, key=lambda item: item[0])
            return [document], step
        else:
            documents = documents[:self.retrieval["retain"]]
        if simple:
            return documents, None
        prompt = self.prompts.step(question.text, reasoning, documents)
        return documents, self.generator.greedy(prompt, STOPS).text.strip()

    def finalize(self, question, reasoning, knowledge):
        prompt_r = self.prompts.from_reasoning(question, reasoning)
        mode = self.policy.final
        if not knowledge or mode == "reasoning":
            return self.candidate(prompt_r, cue_in_prompt=True), "R", {}
        prompt_k = self.prompts.from_knowledge(question, knowledge)
        if mode == "knowledge":
            return self.candidate(prompt_k), "K", {}
        candidates = {"R": self.candidate(prompt_r, cue_in_prompt=True), "K": self.candidate(prompt_k)}
        scores = {
            "R": self.grss.score(prompt_r, energy=mode == "energy", stops=("\n", *STOPS)),
            "K": self.grss.score(prompt_k, energy=mode == "energy"),
        }
        if mode == "seakr":
            valid = [strategy for strategy in ("K", "R")
                     if candidates[strategy] and "unknown" not in candidates[strategy].casefold()]
            selected = min(valid, key=scores.get) if valid else "K"
        else:
            selected = min(scores, key=scores.get)
        return candidates[selected], selected, scores

    def solve(self, question):
        started = time.perf_counter()
        times = StageTimes()
        reasoning, knowledge, trace = [], [], []
        simple = self.settings["rounds"] == 1
        final_cue = ANSWER_CUE if self.policy.reference else FINAL_CUE
        reference_answer = None
        direct = None
        for _ in range(self.settings["rounds"]):
            with times.measure("trigger"):
                prompt = self.prompts.step(question.text, reasoning)
                draft = self.generator.greedy(prompt, STOPS)
                if self.policy.reference and not simple and ANSWER_CUE.search(draft.text):
                    retrieve, salience = False, None
                else:
                    retrieve, salience = self.trigger(prompt, draft)
            step = draft.text.strip()
            direct = extract_answer(draft.text)
            query, documents = None, []
            rind = salience if self.policy.trigger == "rind" else None
            if retrieve:
                with times.measure("evidence"):
                    query = self.query(question.text, reasoning, prompt, draft, salience)
                    prefix = rind.generated_prefix if rind and not simple else ""
                    context = [*reasoning, prefix] if prefix else reasoning
                    documents, revised = self.evidence(question, context, knowledge, query)
                    self.add_evidence(knowledge, documents)
                    if documents and not simple:
                        step = " ".join(part for part in (prefix, revised) if part)
                    if simple and self.policy.ranking == "dispersion":
                        reference_answer = revised
            if not simple and step:
                reasoning.append(step)
            trace.append({
                "draft": draft.text, "accepted_step": step if not simple else None,
                "query": query, "documents": [doc.id for doc in documents],
                "salient_positions": [token.position for token in salience.salient_positions]
                if salience and self.policy.trigger != "rind" else [],
            })
            if rind:
                trace[-1]["rind_hits"] = [draft.text[start:end] for start, end in rind.hits]
            if final_cue.search(step):
                break
            if self.policy.reference and not simple and (
                (retrieve and not documents) or len(knowledge) >= self.reference["max_cached_docs"]
            ):
                break
        with times.measure("final"):
            if simple:
                scores = {}
                if knowledge:
                    selected = "K"
                    answer = reference_answer if reference_answer is not None else self.candidate(
                        self.prompts.from_knowledge(question.text, knowledge),
                    )
                else:
                    selected = "R"
                    answer = direct or self.candidate(self.prompts.from_reasoning(question.text, [draft.text]),
                                                      cue_in_prompt=True)
            else:
                answer, selected, scores = self.finalize(question.text, reasoning, knowledge)
        return {
            "final_answer": answer, "strategy": selected, "strategy_scores": scores,
            "reasoning": reasoning, "knowledge_ids": [doc.id for doc in knowledge], "trace": trace,
            "seconds": {"total": time.perf_counter() - started, **vars(times)},
        }
