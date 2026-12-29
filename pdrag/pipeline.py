"""Inference over the reasoning cache R and the knowledge cache K."""

from contextlib import contextmanager
from dataclasses import dataclass
import math
import time

from .prompts import CUE, FINAL_CUE, SEAKR_STOPS, STOPS, Prompt, SeaKRPrompts, extract_answer, seakr_answer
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
        self.prompts = SeaKRPrompts(prompts.dataset, prompts.n_shot) if policy.reference else prompts
        self.seakr_prompts = self.prompts if policy.reference else None
        if policy.final == "seakr":
            self.seakr_prompts = SeaKRPrompts(prompts.dataset, prompts.n_shot)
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

    def trigger(self, prompt, draft, stops=STOPS):
        mode = self.policy.trigger
        if mode == "always" and self.settings["rounds"] == 1:
            return True, None
        if mode == "rind":
            rind = self.dragin.rind(draft, self.settings["threshold"])
            return bool(rind), rind
        salience = None
        if mode != "dispersion":
            salience = self.strt.score(draft, self.settings["threshold"])
        if mode == "dispersion":
            score = self.grss.score(prompt, stops=stops)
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
        completion = self.generator.greedy(prompt, ("\n", *STOPS) if cue_in_prompt else STOPS)
        return extract_answer(completion.text, cue_in_prompt=cue_in_prompt) or completion.text.strip()

    def reference_candidate(self, prompt, stops, *, draft=None, singlehop=False):
        if draft is None:
            draft = self.generator.greedy(prompt, stops)
        answer = seakr_answer(draft.text)
        if answer:
            return answer, prompt, stops
        continuation = draft.text if singlehop else ""
        retry = Prompt(f"{prompt.text}{continuation} {CUE} ")
        retry_stops = stops if "\n" in stops else (*stops, "\n")
        completion = self.generator.greedy(retry, retry_stops, max_tokens=20 if singlehop else None)
        return completion.text.strip(), retry, retry_stops

    def evidence(self, question, reasoning, knowledge, query, *, ranking_trace=None):
        rank_mode = self.policy.ranking
        simple = self.settings["rounds"] == 1
        if simple and self.policy.query not in {"qfs", "maximum"}:
            count = self.retrieval["recall"]
            if rank_mode == "dispersion":
                count = self.reference.get("singlehop_recall", 3)
            if len(question.contexts) < count:
                raise ValueError(f"{question.qid}: expected {count} offline candidates, found {len(question.contexts)}")
            documents = [Document(doc_id, text.strip())
                         for doc_id, text in question.contexts[:count] if text.strip()]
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
            if ranking_trace is None:
                documents = self.reranker.rank(rerank_query, documents, self.retrieval["retain"])
            else:
                documents = self.reranker.rank(rerank_query, documents, self.retrieval["retain"],
                                               ranking_trace=ranking_trace)
        elif rank_mode == "dispersion":
            known = {doc.id for doc in knowledge}
            ranked = []
            for doc in documents:
                if doc.id in known:
                    continue
                if simple:
                    prompt = self.prompts.step(question.text, [], [doc])
                    stops = ("\n", *SEAKR_STOPS)
                    answer, _, _ = self.reference_candidate(prompt, stops, singlehop=True)
                    ranked.append((self.grss.score(prompt, stops=stops), doc, answer))
                else:
                    prompt = self.prompts.step(question.text, reasoning, [*knowledge, doc])
                    stops = self.step_stops(reasoning)
                    completion = self.generator.greedy(prompt, stops)
                    if completion.text.strip():
                        ranked.append((self.grss.score(prompt, stops=stops), doc, completion.text.strip()))
            if not ranked:
                return [], None
            _, document, step = min(ranked, key=lambda item: item[0])
            return [document], step
        else:
            documents = documents[:self.retrieval["retain"]]
        if simple:
            return documents, None
        evidence = documents
        if self.policy.query == "reference":
            evidence = list(knowledge)
            self.add_evidence(evidence, documents)
        prompt = self.prompts.step(question.text, reasoning, evidence)
        return documents, self.generator.greedy(prompt, self.step_stops(reasoning)).text.strip()

    def step_stops(self, reasoning):
        if not self.policy.reference:
            return STOPS
        if self.settings["rounds"] == 1:
            return ("\n", *SEAKR_STOPS)
        stops = (*SEAKR_STOPS, ". ")
        return ("\n", *stops) if reasoning else stops

    def seakr_finalize(self, question, reasoning, knowledge):
        steps = list(reasoning)
        if steps:
            sentences = self.qrsr.nlp(steps[-1]).sents
            last = " ".join(sentence.text for sentence in sentences
                            if "the answer is" not in sentence.text.casefold()
                            and "is the answer" not in sentence.text.casefold())
            steps = [*steps[:-1], last] if last.strip() else steps[:-1]
        stops_r = ("\n", *SEAKR_STOPS)
        prompt_r = self.seakr_prompts.step(question, [], steps)
        prompt_k = self.seakr_prompts.step(question, [], knowledge)
        answer_r, _, _ = self.reference_candidate(prompt_r, stops_r)
        answer_k, context_k, stops_k = self.reference_candidate(prompt_k, SEAKR_STOPS)
        scores = {"R": self.grss.score(prompt_r, stops=stops_r),
                  "K": self.grss.score(context_k, stops=stops_k)}
        candidates = {"R": answer_r, "K": answer_k}
        valid = [strategy for strategy in ("K", "R")
                 if candidates[strategy] and "unknown" not in candidates[strategy].casefold()]
        selected = min(valid, key=scores.get) if valid else "K"
        return candidates[selected], selected, scores

    def finalize(self, question, reasoning, knowledge):
        mode = self.policy.final
        if self.seakr_prompts is not None:
            return self.seakr_finalize(question, reasoning, knowledge)
        if mode == "knowledge":
            return self.candidate(self.prompts.from_knowledge(question, knowledge)), "K", {}
        prompt_r = self.prompts.from_reasoning(question, reasoning)
        if not knowledge or mode == "reasoning":
            return self.candidate(prompt_r, cue_in_prompt=True), "R", {}
        prompt_k = self.prompts.from_knowledge(question, knowledge)
        candidates = {"R": self.candidate(prompt_r, cue_in_prompt=True), "K": self.candidate(prompt_k)}
        scores = {
            "R": self.grss.score(prompt_r, energy=mode == "energy", stops=("\n", *STOPS)),
            "K": self.grss.score(prompt_k, energy=mode == "energy"),
        }
        selected = min(scores, key=scores.get)
        return candidates[selected], selected, scores

    def solve(self, question):
        started = time.perf_counter()
        times = StageTimes()
        reasoning, knowledge, trace = [], [], []
        simple = self.settings["rounds"] == 1
        searched_queries = set()
        reference_answer = None
        for _ in range(self.settings["rounds"]):
            with times.measure("trigger"):
                prompt = self.prompts.step(question.text, reasoning)
                stops = self.step_stops(reasoning)
                draft = self.generator.greedy(prompt, stops)
                retrieve, salience = self.trigger(prompt, draft, stops)
                if self.policy.reference and not simple and seakr_answer(draft.text):
                    retrieve, salience = False, None
            step = draft.text.strip()
            query, documents, ranking_trace = None, [], []
            rind = salience if self.policy.trigger == "rind" else None
            if retrieve:
                with times.measure("evidence"):
                    query = self.query(question.text, reasoning, prompt, draft, salience)
                    prefix = rind.generated_prefix if rind and not simple else ""
                    context = [*reasoning, prefix] if prefix else reasoning
                    if not (self.policy.query == "reference" and not simple and query in searched_queries):
                        documents, revised = self.evidence(question, context, knowledge, query,
                                                           ranking_trace=ranking_trace)
                        self.add_evidence(knowledge, documents)
                        if documents and not simple:
                            step = " ".join(part for part in (prefix, revised) if part)
                        if simple and self.policy.ranking == "dispersion":
                            reference_answer = revised
                    searched_queries.add(query)
            exhausted = self.policy.reference and not simple and retrieve and not documents
            if not simple and step and not exhausted:
                reasoning.append(step)
            positions = [] if rind or salience is None else salience.salient_positions
            trace.append({
                "draft": draft.text, "accepted_step": step if not simple and not exhausted else None,
                "query": query, "documents": [doc.id for doc in documents],
                "salient_positions": [token.position for token in positions],
            })
            if ranking_trace:
                trace[-1]["bge_candidates"] = ranking_trace
            if positions:
                trace[-1]["salience_scores"] = [
                    {"position": token.position, "token": token.text, "score": token.salience}
                    for token in positions
                ]
            if rind:
                trace[-1]["rind_hits"] = [draft.text[start:end] for start, end in rind.hits]
            if self.policy.reference and not simple:
                if exhausted or seakr_answer(step) or len(knowledge) >= self.reference["max_cached_docs"]:
                    break
            elif FINAL_CUE.search(step):
                break
        with times.measure("final"):
            if not simple:
                answer, selected, scores = self.finalize(question.text, reasoning, knowledge)
            elif knowledge:
                selected, scores = "K", {}
                if reference_answer is not None:
                    answer = reference_answer
                elif self.policy.reference:
                    evidence_prompt = self.prompts.step(question.text, [], knowledge)
                    answer, _, _ = self.reference_candidate(evidence_prompt, stops, singlehop=True)
                else:
                    answer = self.candidate(self.prompts.from_knowledge(question.text, knowledge))
            else:
                selected, scores = "R", {}
                if self.policy.reference:
                    answer, _, _ = self.reference_candidate(prompt, stops, draft=draft, singlehop=True)
                else:
                    answer = extract_answer(draft.text) or draft.text.strip()
        return {
            "final_answer": answer, "strategy": selected, "strategy_scores": scores,
            "reasoning": reasoning, "knowledge_ids": [doc.id for doc in knowledge], "trace": trace,
            "seconds": {"total": time.perf_counter() - started, **vars(times)},
        }
