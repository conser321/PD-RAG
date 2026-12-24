"""Small regressions for the paper-specific decisions and experiment definitions."""

import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import torch

from experiments.runner import jobs_for, run_job
from pdrag.data import Question, read_json, subset_manifest
from pdrag.generation import Completion
from pdrag.grss import geometric_dispersion
from pdrag.pipeline import PDRAG
from pdrag.policies import POLICIES
from pdrag.prompts import Prompts
from pdrag.qrsr import QRSR
from pdrag.retrieval import Document
from pdrag.strt import Salience, SalientToken, subsequent_attention


CONFIG = read_json(Path(__file__).resolve().parents[1] / "configs/paper.json")


class PaperDecisions(unittest.TestCase):
    def test_strict_subsequent_attention_and_first_hit_sentence(self):
        causal = torch.tensor([[1.0, 0.0, 0.0], [0.2, 0.8, 0.0], [0.6, 0.1, 0.3]])
        torch.testing.assert_close(subsequent_attention(causal), torch.tensor([0.6, 0.1, 0.0]))
        tokens = [
            SalientToken(0, "tie", 0, 0, 3, 1.0, 0.5),
            SalientToken(1, "first", 1, 4, 9, 2.0, 0.3),
            SalientToken(2, "higher", 2, 10, 16, 2.0, 0.9),
        ]
        salience = Salience(tokens, None, 0.5)
        self.assertEqual(salience.salient_positions, tokens[1:])
        self.assertEqual(salience.query_tokens(), tokens[1:2])
        self.assertEqual(salience.query_tokens(use_maximum=True), tokens[2:])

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
        strt = Mock()
        strt.score.return_value = Salience([token], None, 1.0)
        qrsr = Mock()
        qrsr.reformulate.return_value = "verified person"
        grss = Mock()
        grss.score.side_effect = [-5.9, -6.2]
        retriever, reranker = Mock(), Mock()
        retriever.search.return_value = [Document("d1", "Verified evidence.")]
        reranker.rank.return_value = retriever.search.return_value
        pipeline = PDRAG(generator, strt, qrsr, grss, retriever, reranker, Prompts("twowikihop", 0),
                         CONFIG["datasets"]["twowikihop"], CONFIG, POLICIES["pdrag"])
        result = pipeline.solve(Question(0, "q", "Who?", ("K answer",)))
        self.assertEqual(result["final_answer"], "K answer")
        self.assertEqual(result["reasoning"], [results[1]])
        self.assertEqual(result["knowledge_ids"], ["d1"])
        retriever.search.assert_called_once_with("verified person", 10)
        self.assertEqual(grss.score.call_count, 2)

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

    def test_bare_answer_phrase_does_not_end_the_multihop_loop(self):
        generator, strt = Mock(), Mock()
        generator.greedy.side_effect = [Completion(text, [], [], [], []) for text in (
            "The answer is unsettled.", "So the answer is R.", "R.",
        )]
        strt.score.return_value = Salience([], None, 0.8)
        pipeline = PDRAG(generator, strt, Mock(), Mock(), Mock(), Mock(),
                         Prompts("hotpotqa", 0), CONFIG["datasets"]["hotpotqa"], CONFIG,
                         POLICIES["pdrag"])
        result = pipeline.solve(Question(0, "q", "Who?", ("R",)))
        self.assertEqual(result["reasoning"], ["The answer is unsettled.", "So the answer is R."])
        self.assertEqual(result["final_answer"], "R")

    def test_empty_knowledge_uses_greedy_reasoning_without_sampling(self):
        generator, strt, grss, retriever = (Mock() for _ in range(4))
        generator.greedy.side_effect = [
            Completion("Because so. So the answer is R.", [], [], [], []),
            Completion("R.", [], [], [], []),
        ]
        strt.score.return_value = Salience([], None, 0.8)
        pipeline = PDRAG(generator, strt, Mock(), grss, retriever, Mock(), Prompts("hotpotqa", 0),
                         CONFIG["datasets"]["hotpotqa"], CONFIG, POLICIES["pdrag"])
        result = pipeline.solve(Question(0, "q", "Who?", ("R",)))
        self.assertEqual(result["final_answer"], "R")
        grss.score.assert_not_called()
        retriever.search.assert_not_called()


class ExperimentProtocol(unittest.TestCase):
    def test_job_matrix(self):
        self.assertEqual(len(list(jobs_for("main"))), 6)
        self.assertEqual(len(list(jobs_for("design_validation"))), 30)
        self.assertEqual(len(list(jobs_for("efficiency"))), 12)
        self.assertEqual(len(list(jobs_for("ablation"))), 17)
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
            generator, strt = Mock(), Mock()
            generator.greedy.return_value = Completion("So the answer is R.", [], [], [], [])
            strt.score.return_value = Salience([], None, 0.8)
            backend = Mock(generator=generator, strt=strt)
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


if __name__ == "__main__":
    unittest.main()
