"""Training-split calibration of the ASRT retrieval threshold."""

from math import isfinite
import random

from .data import read_json
from .prompts import FINAL_CUE, STOPS


def empirical_quantile(scores, probability):
    ordered = sorted(scores)
    if not ordered or not 0 <= probability <= 1 or not all(isfinite(x) for x in ordered):
        raise ValueError("Calibration requires valid step scores and a quantile in [0, 1]")
    index = (len(ordered) - 1) * probability
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (index - lower) * (ordered[upper] - ordered[lower])


def training_questions(path, size, seed):
    rows = read_json(path)
    if not isinstance(rows, list):
        raise ValueError("Expected a JSON array of questions from the training split")
    questions = [row if isinstance(row, str) else row["question"] for row in rows]
    questions = [text.strip() for text in questions if text.strip()]
    if len(questions) < size:
        raise ValueError(f"{path}: expected at least {size} training questions")
    indices = sorted(random.Random(seed).sample(range(len(questions)), size))
    return [questions[index] for index in indices]


def calibration_settings(dataset, config, checkpoint, revision):
    return {
        "dataset": dataset,
        "checkpoint": checkpoint,
        "revision": revision,
        "rounds": config["datasets"][dataset]["rounds"],
        "generation": config["generation"],
        "epsilon": config["asrt"]["epsilon"],
        "spacy_model": config["retrieval"]["spacy_model"],
        "num_questions": config["asrt"]["calibration_size"],
        "seed": config["asrt"]["calibration_seed"],
    }


def calibrated_threshold(artifact, dataset, config, checkpoint, revision, m, rho):
    if artifact["settings"] != calibration_settings(dataset, config, checkpoint, revision):
        raise ValueError(f"Calibration settings do not match the {dataset} run")
    return empirical_quantile(artifact["scores"][str(m)], 1 - rho)


def step_scores(questions, rounds, prompts, generator, asrt, counts):
    scores = {str(m): [] for m in counts}
    for question in questions:
        reasoning = []
        for _ in range(rounds):
            draft = generator.greedy(prompts.step(question, reasoning), STOPS)
            salience = asrt.score(draft, 0.0)
            if salience.tokens:
                for m in counts:
                    scores[str(m)].append(salience.aggregate(m))
            if draft.text.strip():
                reasoning.append(draft.text.strip())
            if FINAL_CUE.search(draft.text):
                break
    return scores
