"""Score external baseline predictions against the designated benchmark split."""

import argparse
import json
from pathlib import Path

from experiments.runner import ALL, DEFAULT_CONFIG
from pdrag.data import load_questions, read_json
from pdrag.metrics import score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=ALL)
    parser.add_argument("--predictions", type=Path, required=True, help="JSONL with dataset_index and final_answer")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    settings = read_json(args.config)["datasets"][args.dataset]
    path = args.data_root / settings["path"]
    aliases = path.with_name("id_aliases.json") if args.dataset == "twowikihop" else None
    questions = load_questions(args.dataset, path, expected=settings["size"], aliases_path=aliases)
    with args.predictions.open(encoding="utf-8-sig") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    by_index = {row["dataset_index"]: row for row in rows}
    if len(rows) != len(questions) or set(by_index) != set(range(len(questions))):
        raise ValueError("Predictions must cover the full split once, using zero-based dataset_index values")
    values = []
    for question in questions:
        row = by_index[question.index]
        if "qid" in row and str(row["qid"]) != question.qid:
            raise ValueError(f"Question ID mismatch at index {question.index}")
        values.append(score(row["final_answer"], question.answers))
    print(json.dumps({
        "dataset": args.dataset, "num_questions": len(questions),
        "em": sum(em for em, _ in values) / len(values),
        "f1": sum(f1 for _, f1 in values) / len(values),
    }, indent=2))


if __name__ == "__main__":
    main()
