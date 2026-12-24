"""Load the designated evaluation splits and build shared sample manifests."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random


@dataclass(frozen=True)
class Question:
    index: int
    qid: str
    text: str
    answers: tuple[str, ...]
    contexts: tuple[tuple[str, str], ...] = ()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(value):
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def answers(value):
    values = value if isinstance(value, list) else [value]
    result = tuple(str(item).strip() for item in values if item is not None and str(item).strip())
    if not result:
        raise ValueError("Evaluation record has no reference answer")
    return result


def iirc_records(passages):
    for passage in passages:
        for item in passage["questions"]:
            target = item["answer"]
            kind = target["type"]
            if kind == "none":
                continue
            if kind in {"value", "binary"}:
                yield {**item, "answer": target["answer_value"]}
            elif kind == "span":
                yield {**item, "answer": [span["text"] for span in target["answer_spans"]]}
            else:
                raise ValueError(f"Unsupported IIRC answer type: {kind}")


def load_questions(dataset, path, *, expected=None, aliases_path=None):
    path = Path(path)
    rows = read_json(path)
    if not isinstance(rows, list):
        raise ValueError(f"Expected an array of evaluation records in {path}")
    if dataset == "iirc":
        rows = list(iirc_records(rows))
    if expected is not None and len(rows) != expected:
        raise ValueError(f"{dataset}: expected {expected} questions, found {len(rows)} in {path}")

    aliases = {}
    if dataset == "twowikihop" and aliases_path is not None:
        with Path(aliases_path).open(encoding="utf-8-sig") as handle:
            aliases = {row["Q_id"]: row["aliases"] for line in handle if line.strip()
                       for row in [json.loads(line)]}

    questions = []
    for index, row in enumerate(rows):
        qid = str(row.get("qid") or row.get("_id") or f"{dataset}_index_{index}")
        question = str(row["question"]).strip()
        if not question:
            raise ValueError(f"{dataset}: empty question at row {index}")
        reference = answers(row.get("answer", row.get("answers")))
        extra = aliases.get(row.get("answer_id"), [])
        contexts = tuple(
            (str(ctx.get("id", f"{qid}:{rank}")), str(ctx.get("doc") or ctx.get("text") or ""))
            for rank, ctx in enumerate(row.get("ctxs") or [])
        ) if dataset in {"nq", "tq", "sq"} else ()
        questions.append(Question(index, qid, question, reference + tuple(extra), contexts))
    return questions


def subset_manifest(dataset, records, sample):
    count = sample["size"]
    if count < 1 or count > len(records):
        raise ValueError(f"{dataset}: cannot sample {count} of {len(records)} questions")
    seed = sample["seed"]
    indices = sorted(random.Random(f"{seed}:{dataset}").sample(range(len(records)), count))
    population = [[row.qid, row.text] for row in records]
    return {
        "dataset": dataset, "seed": seed, "size": count, "population_size": len(records),
        "population_sha256": digest(population),
        "samples": [{"index": index, "qid": records[index].qid} for index in indices],
    }


def select_subset(dataset, records, sample, manifest_path=None):
    expected = subset_manifest(dataset, records, sample)
    if manifest_path is not None:
        stored = read_json(manifest_path)
        if stored != expected:
            raise ValueError(f"Sample manifest does not match {dataset}: {manifest_path}")
    return [records[item["index"]] for item in expected["samples"]]
