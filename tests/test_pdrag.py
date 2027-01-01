"""Small regressions for the paper-specific decisions and experiment definitions."""

import json
import math
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from experiments.runner import jobs_for, run_job
from pdrag.calibration import calibration_settings, empirical_quantile
from pdrag.data import Question, read_json, subset_manifest
from pdrag.dragin import DRAGIN
from pdrag.generation import Completion, VLLMGenerator
from pdrag.grss import geometric_dispersion
from pdrag.metrics import score
from pdrag.pipeline import PDRAG
from pdrag.policies import POLICIES
from pdrag.prompts import Prompts
from pdrag.qrsr import QRSR
from pdrag.retrieval import Document
from pdrag.asrt import Salience, SalientToken, subsequent_attention


CONFIG = read_json(Path(__file__).resolve().parents[1] / "configs/paper.json")


class PaperDecisions(unittest.TestCase):
    def test_asrt_normalizes_and_aggregates_top_tokens_across_sentences(self):
        causal = torch.tensor([[1.0, 0.0, 0.0], [0.2, 0.8, 0.0], [0.6, 0.1, 0.3]])
        torch.testing.assert_close(subsequent_attention(causal), torch.tensor([0.6, 0.1, 0.0]))
        tokens = [
            SalientToken(0, "tie", 0, 0, 3, 1.0, 0.5),
            SalientToken(1, "first", 1, 4, 9, 2.0, 0.3),
            SalientToken(2, "higher", 2, 10, 16, 2.0, 0.9),
        ]
        salience = Salience(tokens, None, 0.5)
        self.assertEqual(salience.query_tokens(), [tokens[2], tokens[1]])
        self.assertEqual(salience.query_tokens(use_maximum=True), tokens[2:])
        self.assertAlmostEqual(salience.step_score, 0.6 / 0.100001)
        self.assertTrue(salience.retrieves)
        self.assertFalse(Salience(tokens, None, salience.step_score).retrieves)
        self.assertFalse(Salience([], None, -1.0).retrieves)
        self.assertAlmostEqual(Salience(tokens, None, 0.5, normalize=False).step_score, 1.2)
        self.assertAlmostEqual(Salience(tokens, None, 0.5, m=1).step_score, 1.2 / 0.100001)

    def test_grss_centers_rows_and_normalizes_log_determinant(self):
        vectors = torch.tensor([[2.0, 0.0], [4.0, 2.0]])
        alpha = 0.001
        self.assertAlmostEqual(geometric_dispersion(vectors, alpha), math.log(alpha * (4 + alpha)) / 2)

    def test_prefix_is_reranked_then_restored_to_original_order(self):
        prompts = Prompts("twowikihop", 0)
        prompt = prompts.step("Denver Denver Colorado", ["Mountains"])
        words = {
            "Mountains": [(0, "Mountains")],
            "Denver Denver Colorado": [(0, "Denver"), (7, "Denver"), (14, "Colorado")],
        }

        def tag(text):
            output = []
            for index, value in words[text]:
                word = Mock(text=value, idx=index, is_stop=False, is_space=False, pos_="PROPN")
                output.append(word)
            return output

        reasoning, question = [start for start, _ in prompt.prefix_spans]
        offsets = [(reasoning, reasoning + 9), (question, question + 6),
                   (question + 7, question + 13), (question + 14, question + 22)]
        completion = Completion("Unknown", [1, 2, 3, 4], offsets, [5], [])
        hit = SalientToken(0, "Unknown", 0, 0, 7, 3.0, 0.5)
        salience = Salience([hit], torch.tensor([[0.2, 0.4, 0.3, 0.1]]), 1.0)
        self.assertEqual(QRSR(tag).reformulate(prompt, completion, salience, 2, "fallback"),
                         "Mountains Denver")

    def test_full_path_discards_draft_and_compares_cache_candidates(self):
        generator = Mock()
        results = ["Unverified person.", "New evidence. So the answer is verified.", "R answer.", "So the answer is K answer."]
        generator.greedy.side_effect = [Completion(text, [], [], [], []) for text in results]
        token = SalientToken(0, "person", 0, 0, 6, 2.0, 0.75)
        asrt = Mock()
        asrt.score.return_value = Salience([token], None, 1.0, normalize=False)
        qrsr = Mock()
        qrsr.reformulate.return_value = "verified person"
        grss = Mock()
        grss.score.side_effect = [-5.9, -6.2]
        retriever, reranker = Mock(), Mock()
        retriever.search.return_value = [Document("d1", "Verified evidence.")]
        reranker.rank.return_value = retriever.search.return_value
        pipeline = PDRAG(generator, asrt, qrsr, grss, retriever, reranker, Prompts("twowikihop", 0),
                         CONFIG["datasets"]["twowikihop"], CONFIG, POLICIES["pdrag"])
        result = pipeline.solve(Question(0, "q", "Who?", ("K answer",)))
        self.assertEqual(result["final_answer"], "K answer")
        self.assertEqual(result["reasoning"], [results[1]])
        self.assertEqual(result["knowledge_ids"], ["d1"])
        retriever.search.assert_called_once_with("verified person", 10)
        self.assertEqual(grss.score.call_count, 2)
        for greedy, sampled in zip(generator.greedy.call_args_list[-2:], grss.score.call_args_list):
            self.assertEqual(greedy.args[0], sampled.args[0])

    def test_grss_uses_the_candidate_prompt_when_an_answer_cue_is_missing(self):
        generator, grss = Mock(), Mock()
        generator.greedy.side_effect = [Completion(text, [], [], [], []) for text in (
            "Reasoning answer.", "Evidence answer.",
        )]
        grss.score.side_effect = [-5.0, -6.0]
        prompts = Prompts("hotpotqa", 0)
        pipeline = PDRAG(generator, Mock(), Mock(), grss, Mock(), Mock(), prompts,
                         CONFIG["datasets"]["hotpotqa"], CONFIG, POLICIES["pdrag"])
        answer, selected, _ = pipeline.finalize("Who?", ["Reasoning."], [Document("d1", "Evidence.")])
        self.assertEqual((answer, selected), ("Evidence answer.", "K"))
        self.assertEqual(generator.greedy.call_count, 2)
        for generated, sampled in zip(generator.greedy.call_args_list, grss.score.call_args_list):
            self.assertEqual(generated.args[0], sampled.args[0])

    def test_qrsr_ranks_prefix_token_positions_before_selection(self):
        prompt = Prompts("hotpotqa", 0).step("Denver Colorado", [])
        start, _ = prompt.prefix_spans[1]
        offsets = [(start, start + 3), (start + 3, start + 6), (start + 7, start + 15)]
        completion = Completion("Missing", [1, 2, 3], offsets, [4], [])
        token = SalientToken(0, "Missing", 0, 0, 7, 2.0, 0.75)
        salience = Salience([token], torch.tensor([[0.6, 0.0, 0.4]]), 0.8)
        nlp = Mock(side_effect=lambda text: [
            SimpleNamespace(text=match[0], idx=match.start(), is_stop=False, is_space=False, pos_="PROPN")
            for match in re.finditer(r"\w+", text)
        ])
        self.assertEqual(QRSR(nlp).reformulate(prompt, completion, salience, 1, "fallback"), "Den")

    def test_multihop_qrsr_concatenates_original_and_fallback_query(self):
        generator, retriever, reranker = Mock(), Mock(), Mock()
        generator.greedy.return_value = Completion("Evidence-based reasoning.", [], [], [], [])
        retriever.search.return_value = [Document("d1", "Evidence.")]
        reranker.rank.return_value = retriever.search.return_value
        pipeline = PDRAG(generator, Mock(), Mock(), Mock(), retriever, reranker,
                         Prompts("twowikihop", 0), CONFIG["datasets"]["twowikihop"], CONFIG,
                         POLICIES["pdrag"])
        question = Question(0, "q", "Who?", ("R",))
        pipeline.evidence(question, [], [], question.text)
        reranker.rank.assert_called_once_with("Who? Who?", retriever.search.return_value, 3)

    def test_qrsr_ablation_queries(self):
        settings = CONFIG["datasets"]["twowikihop"]
        question = Question(0, "q", "Original question?", ("answer",))
        generator, asrt, qrsr = Mock(), Mock(), Mock()
        retriever, reranker = Mock(), Mock()
        qrsr.reformulate.return_value = "Condensed query"
        retriever.search.return_value = [Document("d1", "Evidence.")]
        reranker.rank.return_value = retriever.search.return_value
        generator.greedy.return_value = Completion("Revised reasoning.", [], [], [], [])
        token = SalientToken(0, "Reasoning", 0, 0, 9, 2.0, 0.75)
        salience = Salience([token], None, 1.0, normalize=False)
        asrt.score.return_value = salience

        for variant, use_maximum, rerank_query in (
            ("without_aggregation", True, "Original question? Condensed query"),
            ("without_joint", False, "Condensed query"),
        ):
            with self.subTest(variant=variant):
                qrsr.reset_mock()
                retriever.reset_mock()
                reranker.reset_mock()
                pipeline = PDRAG(generator, asrt, qrsr, Mock(), retriever, reranker,
                                 Prompts("twowikihop", 0), settings, CONFIG, POLICIES[variant])
                prompt = pipeline.prompts.step(question.text, [])
                draft = Completion("Reasoning.", [], [], [], [])
                self.assertEqual(pipeline.trigger(prompt, draft), (True, salience))
                query = pipeline.query(question.text, [], prompt, draft, salience)
                pipeline.evidence(question, [], [], query)
                qrsr.reformulate.assert_called_once_with(prompt, draft, salience, 25, question.text,
                                                        use_maximum=use_maximum)
                retriever.search.assert_called_once_with("Condensed query", 10)
                reranker.rank.assert_called_once_with(rerank_query, retriever.search.return_value, 3)

    def test_dragin_bge_uses_rind_qfs_and_seakr_selection(self):
        def spans(text):
            return [match.span() for match in re.finditer(r"\w+|[.]", text)]

        def words(text):
            return [SimpleNamespace(text=text[start:end], idx=start,
                                    pos_="PROPN" if text[start:end].isalpha() else "PUNCT",
                                    is_space=False) for start, end in spans(text)]

        class Sentence(list):
            def __init__(self, tokens):
                super().__init__(tokens)
                self.start_char = tokens[0].idx
                self.end_char = tokens[-1].idx + len(tokens[-1].text)

        draft = Completion("Denver. Wrong place.", [6], [], [0, 1, 2, 3, 4], [])
        draft_words = words(draft.text)
        nlp = Mock(side_effect=lambda text: (
            SimpleNamespace(sents=[Sentence(draft_words[:2]), Sentence(draft_words[2:])])
            if text == draft.text else words(text)
        ))
        generator, scorer = Mock(), Mock()
        generator.generated_offsets.return_value = spans(draft.text)
        generator.encode.side_effect = lambda text: (list(range(10, 10 + len(spans(text)))), spans(text))
        generator.tokenizer.eos_token_id = 100
        generator.tokenizer.convert_ids_to_tokens.side_effect = lambda ids: (
            ["\u2581Denver", ".", "\u2581Wrong", "\u2581place", "."] if ids[0] == 0 else
            ["\u2581Colorado", "\u2581Denver", ".", "\u2581Wrong", "\u2581place", "."]
        )
        scorer.attention_and_entropy.return_value = (None, torch.tensor([0.1, 0.0, 3.0, 0.1, 0.0]))
        scorer.rind_importance.return_value = torch.ones(5)
        attention = torch.eye(6)
        attention[2, 2] = 0.0
        attention[2, 1] = 0.8
        attention[2, 0] = 0.2
        scorer.qfs_attention.return_value = attention
        dragin = DRAGIN(generator, scorer, nlp, 35)
        asrt, qrsr, grss, retriever, reranker = (Mock() for _ in range(5))
        qrsr.nlp.side_effect = lambda text: SimpleNamespace(sents=[SimpleNamespace(text=text)])
        generator.greedy.side_effect = [draft, *[
            Completion(text, [], [], [], []) for text in (
                "So the answer is revised.", "So the answer is Unknown.", "So the answer is supported.",
            )
        ]]
        grss.score.side_effect = [-6.5, -6.0]
        retriever.search.return_value = [Document("d1", "Evidence.")]
        reranker.rank.return_value = retriever.search.return_value
        pipeline = PDRAG(generator, asrt, qrsr, grss, retriever, reranker, Prompts("twowikihop", 0),
                         CONFIG["datasets"]["twowikihop"], CONFIG, POLICIES["dragin_bge"], dragin=dragin)
        result = pipeline.solve(Question(0, "q", "Colorado", ("supported",)))
        self.assertEqual(result["reasoning"], ["Denver. So the answer is revised."])
        self.assertEqual(result["trace"][0]["rind_hits"], ["Wrong"])
        self.assertEqual(result["final_answer"], "supported")
        self.assertEqual(grss.score.call_count, 2)
        asrt.score.assert_not_called()
        qrsr.reformulate.assert_not_called()
        retriever.search.assert_called_once_with("Colorado Denver. place.", 10)
        reranker.rank.assert_called_once_with("Colorado Denver. place.", retriever.search.return_value, 3,
                                              ranking_trace=[])

    def test_singlehop_pdrag_and_ablations_use_offline_candidates(self):
        contexts = tuple((f"d{index}", f"Passage {index}") for index in range(10))
        question = Question(0, "q", "Who?", ("evidence",), contexts)
        settings = CONFIG["datasets"]["nq"]
        for variant in ("pdrag", "without_triggering", "without_reranking"):
            with self.subTest(variant=variant):
                generator, asrt, grss, retriever, reranker = (Mock() for _ in range(5))
                generator.greedy.side_effect = [
                    Completion(text, [], [], [], []) for text in ("Draft", "So the answer is evidence.")
                ]
                token = SalientToken(0, "Draft", 0, 0, 5, 2.0, 0.75)
                asrt.score.return_value = Salience([token], None, 0.8, normalize=False)
                reranker.rank.side_effect = lambda _query, docs, count, **_kwargs: docs[-count:]
                pipeline = PDRAG(generator, asrt, Mock(), grss, retriever, reranker,
                                 Prompts("nq", 0), settings, CONFIG, POLICIES[variant])
                result = pipeline.solve(question)
                self.assertEqual(result["final_answer"], "evidence")
                self.assertEqual(generator.greedy.call_count, 2)
                retriever.search.assert_not_called()
                grss.score.assert_not_called()
                if variant == "without_reranking":
                    self.assertEqual(result["knowledge_ids"], ["d0", "d1", "d2"])
                    reranker.rank.assert_not_called()
                else:
                    self.assertEqual(result["knowledge_ids"], ["d7", "d8", "d9"])
                    query, candidates, count = reranker.rank.call_args.args
                    self.assertEqual((query, len(candidates), count), (question.text, 10, 3))
                if variant == "without_triggering":
                    asrt.score.assert_not_called()

    def test_singlehop_returns_initial_response_without_a_second_generation(self):
        generator, asrt, grss, retriever, reranker = (Mock() for _ in range(5))
        generator.greedy.return_value = Completion("Initial response.", [], [], [], [])
        asrt.score.return_value = Salience([], None, 0.8)
        pipeline = PDRAG(generator, asrt, Mock(), grss, retriever, reranker, Prompts("nq", 0),
                         CONFIG["datasets"]["nq"], CONFIG, POLICIES["pdrag"])
        result = pipeline.solve(Question(0, "q", "Who?", ("Initial response.",)))
        self.assertEqual(result["final_answer"], "Initial response.")
        generator.greedy.assert_called_once()
        retriever.search.assert_not_called()
        reranker.rank.assert_not_called()
        grss.score.assert_not_called()

    def test_singlehop_seakr_scores_only_first_three_offline_candidates(self):
        generator, asrt, grss, retriever, reranker = (Mock() for _ in range(5))
        generator.greedy.return_value = Completion("So the answer is supported.", [], [], [], [])
        grss.score.side_effect = [-5.0, -6.1, -6.2, -6.3]
        context = tuple((f"d{i}", f"Passage {i}") for i in range(10))
        pipeline = PDRAG(generator, asrt, Mock(), grss, retriever, reranker, Prompts("nq", 0),
                         CONFIG["datasets"]["nq"], CONFIG, POLICIES["reference"])
        result = pipeline.solve(Question(0, "q", "Who?", ("supported",), context))
        self.assertEqual(result["knowledge_ids"], ["d2"])
        self.assertEqual(grss.score.call_count, 4)
        retriever.search.assert_not_called()
        reranker.rank.assert_not_called()

    def test_grss_samples_replace_the_terminal_token_after_generation(self):
        generator = VLLMGenerator.__new__(VLLMGenerator)
        generator.encode = Mock(return_value=([101], []))
        generator.max_tokens, generator.seed, generator.eos = 3, 42, 99
        generator.engine = Mock()
        generator.engine.generate.return_value = [SimpleNamespace(outputs=[
            SimpleNamespace(token_ids=[1, 2, 3], finish_reason="length"),
            SimpleNamespace(token_ids=[4, 5], finish_reason="stop"),
        ])]
        parameters = Mock()
        with patch.dict(sys.modules, {"vllm": SimpleNamespace(SamplingParams=parameters)}):
            _, samples = generator.samples(Prompts("nq", 0).step("Who?", []),
                                           CONFIG["grss"] | {"samples": 2}, ("\n\n",))
        self.assertEqual(samples, [[1, 2, 99], [4, 99]])
        self.assertNotIn("logits_processors", parameters.call_args.kwargs)

    def test_empty_prediction_scores_zero(self):
        self.assertEqual(score("", (".",)), (0, 0.0))

    def test_bare_answer_phrase_does_not_end_the_multihop_loop(self):
        generator, asrt = Mock(), Mock()
        generator.greedy.side_effect = [Completion(text, [], [], [], []) for text in (
            "The answer is unsettled.", "So the answer is R.", "R.",
        )]
        asrt.score.return_value = Salience([], None, 0.8)
        pipeline = PDRAG(generator, asrt, Mock(), Mock(), Mock(), Mock(),
                         Prompts("hotpotqa", 0), CONFIG["datasets"]["hotpotqa"], CONFIG,
                         POLICIES["pdrag"])
        result = pipeline.solve(Question(0, "q", "Who?", ("R",)))
        self.assertEqual(result["reasoning"], ["The answer is unsettled.", "So the answer is R."])
        self.assertEqual(result["final_answer"], "R")

    def test_empty_knowledge_uses_greedy_reasoning_without_sampling(self):
        generator, asrt, grss, retriever = (Mock() for _ in range(4))
        generator.greedy.side_effect = [
            Completion("Because so. So the answer is R.", [], [], [], []),
            Completion("R.", [], [], [], []),
        ]
        asrt.score.return_value = Salience([], None, 0.8)
        pipeline = PDRAG(generator, asrt, Mock(), grss, retriever, Mock(), Prompts("hotpotqa", 0),
                         CONFIG["datasets"]["hotpotqa"], CONFIG, POLICIES["pdrag"])
        result = pipeline.solve(Question(0, "q", "Who?", ("R",)))
        self.assertEqual(result["final_answer"], "R")
        grss.score.assert_not_called()
        retriever.search.assert_not_called()


class ExperimentProtocol(unittest.TestCase):
    def test_job_matrix(self):
        self.assertEqual(len(list(jobs_for("main"))), 6)
        self.assertEqual(len(list(jobs_for("design_validation"))), 36)
        self.assertEqual(len(list(jobs_for("efficiency"))), 12)
        self.assertEqual(len(list(jobs_for("ablation"))), 30)
        self.assertEqual(len(list(jobs_for("trigger_comparison"))), 6)
        for dataset in ("twowikihop", "hotpotqa", "nq"):
            counts = list(jobs_for("salient_token_sensitivity", [dataset]))
            rates = list(jobs_for("trigger_rate_sensitivity", [dataset]))
            self.assertEqual([job.m for job in counts], [1, 2, 3, 4, 5])
            self.assertEqual([job.rho for job in rates], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
            self.assertTrue(all(job.split == "sample" and job.variant == "pdrag" for job in counts + rates))
        for variant in ("without_aggregation", "without_joint"):
            self.assertEqual([job.dataset for job in jobs_for("ablation", variants=[variant])],
                             ["twowikihop", "hotpotqa"])
        self.assertEqual(len(list(jobs_for("backbones"))), 12)

    def test_subset_is_reproducible_for_same_split_and_seed(self):
        records = [Question(i, f"qid-{i}", f"Question {i}?", ("answer",)) for i in range(700)]
        one = subset_manifest("nq", records, CONFIG["subset"])
        two = subset_manifest("nq", records, CONFIG["subset"])
        self.assertEqual(one, two)
        self.assertEqual(len({row["index"] for row in one["samples"]}), 500)

    def test_runner_resumes_matching_question_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = Mock(output=Path(tmp), scoring_device="cpu", reranker_device="cpu",
                        reranker=None, elasticsearch="http://localhost:9200",
                        index=None, vllm_memory_fraction=0.92, limit=1)
            generator, asrt = Mock(), Mock()
            generator.greedy.return_value = Completion("So the answer is R.", [], [], [], [])
            asrt.score.return_value = Salience([], None, 0.8)
            backend = Mock(generator=generator, asrt=asrt)
            factory = Mock(return_value=backend)
            job = next(jobs_for("main", ["nq"]))
            questions = [Question(0, "q", "Who?", ("R",))]
            for _ in range(2):
                metrics = run_job(job, args, CONFIG, "checkpoint", None, factory, questions, {}, "code")
                self.assertEqual(metrics["em"], 1.0)
                self.assertEqual(metrics["num_questions"], 1)
            factory.assert_called_once()
            with self.assertRaisesRegex(ValueError, "Run settings or data changed"):
                run_job(job, args, CONFIG, "different", None, factory, questions, {}, "code")

    def test_sensitivity_uses_the_same_calibration_scores_at_different_quantiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = Mock(output=Path(tmp), calibration_dir=Path(tmp), scoring_device="cpu",
                        reranker_device="cpu", reranker=None, elasticsearch="http://localhost:9200",
                        index=None, vllm_memory_fraction=0.92, limit=1)
            cases = list(range(11))
            artifact = {"settings": calibration_settings("twowikihop", CONFIG, "checkpoint", None),
                        "scores": {"2": cases}}
            (args.calibration_dir / "twowikihop.json").write_text(json.dumps(artifact), encoding="utf-8")

            generator, asrt = Mock(), Mock()
            generator.greedy.return_value = Completion("So the answer is R.", [], [], [], [])
            asrt.score.side_effect = lambda _draft, threshold, **_: Salience([], None, threshold)
            factory = Mock(return_value=Mock(generator=generator, asrt=asrt))
            questions = [Question(0, "q", "Who?", ("R",))]
            sweep = list(jobs_for("trigger_rate_sensitivity", datasets=["twowikihop"]))
            for job in (sweep[0], sweep[-1], sweep[0]):
                metrics = run_job(job, args, CONFIG, "checkpoint", None, factory, questions, {}, "code")
                self.assertEqual(metrics["threshold"], empirical_quantile(cases, 1 - job.rho))
                self.assertEqual((metrics["em"], metrics["f1"]), (1.0, 1.0))
                directory = args.output / "twowikihop/pdrag/llama2_chat" / f"rho-{job.rho:.1f}"
                self.assertTrue((directory / "run.json").is_file())
            self.assertEqual([call.args[1] for call in asrt.score.call_args_list], [9.0, 4.0])
            self.assertEqual(CONFIG["datasets"]["twowikihop"]["threshold"], 0.9826)


if __name__ == "__main__":
    unittest.main()
