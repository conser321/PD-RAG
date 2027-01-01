"""Experiment planning, checkpointing and metrics shared by the experiment suites."""

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import sqlite3
import sysconfig

from pdrag.data import load_questions, load_saved_subset, read_json, select_subset
from pdrag.metrics import score
from pdrag.policies import POLICIES


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/paper.json"
if not DEFAULT_CONFIG.is_file():
    DEFAULT_CONFIG = Path(sysconfig.get_path("data")) / "share/pd-rag/paper.json"
ALL = ("twowikihop", "hotpotqa", "iirc", "nq", "tq", "sq")
MULTIHOP = ("twowikihop", "hotpotqa")
THREE = (*MULTIHOP, "nq")
TABLES = {
    "main": (ALL, ("pdrag",)),
    "design_validation": (ALL, (
        "reference", "dragin_bge", "reference_semantic", "reference_asrt", "reference_qrsr", "pdrag",
    )),
    "efficiency": (ALL, ("reference", "pdrag")),
    "ablation": (THREE, (
        "pdrag", "without_triggering", "without_normalization", "without_top_m", "without_calibration",
        "without_aggregation", "without_reformulation", "without_joint", "without_reranking",
        "without_dispersion", "reasoning_only", "knowledge_only",
    )),
    "trigger_comparison": (THREE, ("pdrag_rind", "pdrag")),
    "salient_token_sensitivity": (THREE, ("pdrag",)),
    "trigger_rate_sensitivity": (THREE, ("pdrag",)),
    "backbones": (THREE, ("pdrag",)),
}
BACKBONES = ("llama2_base", "llama2_chat", "llama3_base", "llama3_chat")
MULTIHOP_ABLATIONS = {
    "without_aggregation", "without_reformulation", "without_joint",
    "without_dispersion", "reasoning_only", "knowledge_only",
}
SALIENT_TOKEN_COUNTS = tuple(range(1, 6))
TARGET_TRIGGER_RATES = tuple(value / 10 for value in range(1, 7))


@dataclass(frozen=True)
class Job:
    dataset: str
    variant: str
    backbone: str
    split: str
    m: int | None = None
    rho: float | None = None

    def record(self):
        return {name: value for name, value in asdict(self).items() if value is not None}


def jobs_for(suite, datasets=None, variants=None, backbones=None):
    suite_datasets, suite_variants = TABLES[suite]
    models = BACKBONES if suite == "backbones" else ("llama2_chat",)
    counts = SALIENT_TOKEN_COUNTS if suite == "salient_token_sensitivity" else (None,)
    rates = TARGET_TRIGGER_RATES if suite == "trigger_rate_sensitivity" else (None,)
    split = "full" if suite == "main" else "sample"
    for backbone in backbones or models:
        for dataset in datasets or suite_datasets:
            for variant in variants or suite_variants:
                if suite == "ablation" and dataset == "nq" and variant in MULTIHOP_ABLATIONS:
                    continue
                for m in counts:
                    for rho in rates:
                        yield Job(dataset, variant, backbone, split, m, rho)


def atomic_write(path, payload):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(payload, encoding="utf-8")
    tmp.replace(path)


def dump(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def sha256_file(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()

def source_digest():
    checksum = hashlib.sha256()
    for name in ("pdrag", "experiments"):
        for path in sorted((ROOT / name).iterdir()):
            if path.suffix in {".py", ".json"}:
                checksum.update(path.name.encode())
                checksum.update(path.read_bytes())
    return checksum.hexdigest()


def statistics(rows):
    counts = len(rows)
    scores = [score(row["final_answer"], row["references"]) for row in rows]
    timings = {stage: sum(row["seconds"][stage] for row in rows)
               for stage in ("total", "trigger", "evidence", "final")}
    return {
        "num_questions": counts,
        "em": sum(em for em, _ in scores) / counts,
        "f1": sum(f1 for _, f1 in scores) / counts,
        "total_seconds": timings["total"],
        "avg_retrievals": sum(row["retrieval_count"] for row in rows) / counts,
        "mean_seconds": {stage: seconds / counts for stage, seconds in timings.items()},
    }


def salience_runtime(args, config, checkpoint, revision):
    import spacy
    import torch

    from pdrag.asrt import ASRT
    from pdrag.generation import VLLMGenerator
    from pdrag.model_scoring import ModelScorer

    if not torch.cuda.is_available():
        raise RuntimeError("The vLLM experiment runner requires a Linux CUDA environment")
    scoring_device = torch.device(args.scoring_device)
    if scoring_device.type == "cuda" and scoring_device.index is not None:
        if scoring_device.index >= torch.cuda.device_count():
            raise RuntimeError(f"Scoring device {scoring_device} is unavailable. Choose a visible --scoring-device.")
    generator = VLLMGenerator(checkpoint, revision, config["generation"], args.vllm_memory_fraction)
    pad_id = generator.tokenizer.pad_token_id
    model = ModelScorer(checkpoint, revision, config["generation"]["dtype"], args.scoring_device,
                        generator.eos if pad_id is None else pad_id)
    nlp = spacy.load(config["retrieval"]["spacy_model"])
    return generator, ASRT(generator, model, nlp, config["asrt"]["epsilon"])


class Runtime:
    def __init__(self, args, config, checkpoint, revision):
        from pdrag.dragin import DRAGIN
        from pdrag.grss import GRSS
        from pdrag.qrsr import QRSR, SemanticReranker
        from pdrag.retrieval import BM25

        generator, self.asrt = salience_runtime(args, config, checkpoint, revision)
        model, nlp = self.asrt.model_scorer, self.asrt.nlp
        self.generator = generator
        singlehop_query_words = config.get("dragin", {}).get("singlehop_query_words", 35)
        self.dragin = DRAGIN(generator, model, nlp, singlehop_query_words)
        self.qrsr = QRSR(nlp)
        self.grss = GRSS(generator, model, config["grss"])
        retrieval = config["retrieval"]
        self.retriever = BM25(args.elasticsearch, args.index or retrieval["index"], generator.tokenizer,
                              retrieval["max_query_tokens"])
        self.reranker = SemanticReranker(args.reranker or retrieval["reranker"],
                                         None if args.reranker else retrieval["reranker_revision"],
                                         args.reranker_device, retrieval)


def inputs(job, args, config):
    settings = config["datasets"][job.dataset]
    path = args.data_root / settings["path"]
    aliases = path.with_name("id_aliases.json") if job.dataset == "twowikihop" else None
    if args.limit and aliases and not aliases.exists():
        aliases = None
    subset_dir = getattr(args, "subset_dir", None)
    if subset_dir is not None:
        path = subset_dir / f"{job.dataset}.json"
        questions = load_saved_subset(job.dataset, path, settings["size"], config["subset"], aliases)
    else:
        questions = load_questions(job.dataset, path, expected=None if args.limit else settings["size"],
                                   aliases_path=aliases)
        if job.split == "sample":
            manifest = args.manifest_dir / f"{job.dataset}.json" if args.manifest_dir else None
            if not args.limit or manifest is not None or len(questions) >= config["subset"]["size"]:
                questions = select_subset(job.dataset, questions, config["subset"], manifest)
    questions = questions[:args.limit] if args.limit else questions
    if not questions:
        raise ValueError(f"No questions selected for {job.dataset}")
    return questions, {"data_sha256": sha256_file(path), "aliases_sha256": sha256_file(aliases) if aliases else None}


def run_job(job, args, config, checkpoint, revision, engine, questions, provenance, code_sha):
    from pdrag.pipeline import PDRAG
    from pdrag.prompts import Prompts

    output = args.output / job.dataset / job.variant / job.backbone
    settings = config["datasets"][job.dataset]
    calibration_record = {}
    if job.m is not None or job.rho is not None:
        from pdrag.calibration import calibrated_threshold

        asrt_settings = config["asrt"]
        m = asrt_settings["m"] if job.m is None else job.m
        rho = asrt_settings["rho"] if job.rho is None else job.rho
        path = args.calibration_dir / f"{job.dataset}.json"
        if not path.is_file():
            raise ValueError(f"Missing {path}. Generate it with python -m experiments.run_calibration.")
        calibration = read_json(path)
        threshold = calibrated_threshold(calibration, job.dataset, config, checkpoint, revision, m, rho)
        output /= f"m-{m}" if job.m is not None else f"rho-{rho:.1f}"
        settings = settings | {"threshold": threshold}
        config = config | {"asrt": asrt_settings | {"m": m, "rho": rho},
                           "datasets": config["datasets"] | {job.dataset: settings}}
        calibration_record = {"threshold": threshold, "m": m, "rho": rho,
                              "calibration_sha256": sha256_file(path)}
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        **job.record(), "settings": config, "checkpoint": checkpoint, "revision": revision,
        "runtime": {key: getattr(args, key) for key in
                    ("scoring_device", "reranker_device", "reranker", "elasticsearch", "index", "vllm_memory_fraction")},
        "limit": args.limit, "code_sha256": code_sha, **provenance, **calibration_record,
        "samples": [[question.index, question.qid] for question in questions],
    }
    plan = dump(metadata)
    runtime = None
    database = sqlite3.connect(output / "progress.sqlite3", timeout=0, isolation_level=None)
    try:
        database.execute("BEGIN IMMEDIATE")
        database.execute("CREATE TABLE IF NOT EXISTS metadata (id INTEGER PRIMARY KEY, plan TEXT)")
        database.execute("CREATE TABLE IF NOT EXISTS answers (position INTEGER PRIMARY KEY, payload TEXT)")
        existing = database.execute("SELECT plan FROM metadata WHERE id=1").fetchone()
        if existing is None:
            database.execute("INSERT INTO metadata VALUES (1, ?)", (plan,))
        elif json.loads(existing[0]) != metadata:
            raise ValueError(f"Run settings or data changed in {output}. Choose a new --output.")
        database.commit()
        done = dict(database.execute("SELECT position, payload FROM answers"))
        for position, question in enumerate(questions):
            if position in done:
                continue
            if runtime is None:
                backend = engine()
                runtime = PDRAG(
                    backend.generator, backend.asrt, backend.qrsr, backend.grss, backend.retriever,
                    backend.reranker, Prompts(job.dataset, config["generation"]["n_shot"]),
                    settings, config, POLICIES[job.variant],
                    dragin=backend.dragin if job.variant == "dragin_bge" else None,
                )
            database.execute("BEGIN IMMEDIATE")
            if database.execute("SELECT 1 FROM answers WHERE position=?", (position,)).fetchone() is None:
                result = runtime.solve(question)
                result.update(qid=question.qid, dataset_index=question.index,
                              question=question.text, references=list(question.answers))
                database.execute("INSERT INTO answers VALUES (?, ?)", (position, dump(result)))
            database.commit()
            if (position + 1) % 20 == 0 or position + 1 == len(questions):
                print(f"{output.relative_to(args.output).as_posix()}: {position + 1}/{len(questions)}", flush=True)

        database.execute("BEGIN IMMEDIATE")
        rows = [json.loads(row[0]) for row in database.execute("SELECT payload FROM answers ORDER BY position")]
        if len(rows) != len(questions):
            raise RuntimeError(f"Incomplete result set in {output}")
        metrics = {**job.record(), **calibration_record, **statistics(rows)}
        atomic_write(output / "results.jsonl", "".join(dump(row) + "\n" for row in rows))
        atomic_write(output / "metrics.json", json.dumps(metrics, indent=2) + "\n")
        atomic_write(output / "run.json", json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
        database.commit()
        return metrics
    finally:
        database.close()


def assignments(values, parser, name):
    result = {}
    for value in values:
        key, separator, target = value.partition("=")
        if key not in BACKBONES or not separator or not target:
            parser.error(f"{name} expects BACKBONE=VALUE")
        result[key] = target
    return result


def main(suite):
    datasets, variants = TABLES[suite]
    parser = argparse.ArgumentParser(description=f"Run the PD-RAG {suite.replace('_', ' ')} suite")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dataset", action="append", choices=datasets)
    parser.add_argument("--variant", action="append", choices=variants)
    if suite == "backbones":
        parser.add_argument("--backbone", action="append", choices=BACKBONES)
    else:
        parser.set_defaults(backbone=None)
    parser.add_argument("--model", action="append", default=[], metavar="BACKBONE=PATH")
    parser.add_argument("--revision", action="append", default=[], metavar="BACKBONE=REVISION")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    samples = parser.add_mutually_exclusive_group()
    samples.add_argument("--manifest-dir", type=Path)
    if suite != "main":
        samples.add_argument("--subset-dir", type=Path, help="Read the saved 500-question dataset files")
    else:
        parser.set_defaults(subset_dir=None)
    parser.add_argument("--calibration-dir", type=Path, default=Path("data/calibration"))
    parser.add_argument("--output", type=Path, default=Path("outputs") / suite)
    parser.add_argument("--elasticsearch", default="http://localhost:9200")
    parser.add_argument("--index")
    parser.add_argument("--scoring-device", default="cuda:1")
    parser.add_argument("--reranker-device", default="cpu")
    parser.add_argument("--reranker")
    parser.add_argument("--vllm-memory-fraction", type=float, default=0.92)
    parser.add_argument("--limit", type=int, help="Run a smoke subset; omit for paper experiments")
    parser.add_argument("--dry-run", action="store_true", help="Print the job matrix without loading models or data")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if not 0 < args.vllm_memory_fraction <= 1:
        parser.error("--vllm-memory-fraction must be in (0, 1]")
    config = read_json(args.config)
    models = config["backbones"] | assignments(args.model, parser, "--model")
    revisions = assignments(args.revision, parser, "--revision")
    for name in ("dataset", "variant", "backbone"):
        selection = getattr(args, name)
        if selection:
            setattr(args, name, list(dict.fromkeys(selection)))
    jobs = list(jobs_for(suite, args.dataset, args.variant, args.backbone))
    if not jobs:
        parser.error("No jobs match the requested filters")
    if args.dry_run:
        print(json.dumps([job.record() | {"checkpoint": models[job.backbone]} for job in jobs], indent=2))
        return

    code_sha = source_digest()
    summary = []
    for name in dict.fromkeys(job.backbone for job in jobs):
        checkpoint, revision = models[name], revisions.get(name)
        engine = None

        def get_runtime():
            nonlocal engine
            if engine is None:
                engine = Runtime(args, config, checkpoint, revision)
            return engine

        group = [job for job in jobs if job.backbone == name]
        for dataset in dict.fromkeys(job.dataset for job in group):
            questions, provenance = inputs(next(job for job in group if job.dataset == dataset), args, config)
            for job in (job for job in group if job.dataset == dataset):
                summary.append(run_job(job, args, config, checkpoint, revision, get_runtime, questions, provenance, code_sha))
        del engine
        if name != jobs[-1].backbone:
            import gc
            import torch

            gc.collect()
            torch.cuda.empty_cache()
    summary_name = "summary.json"
    if args.dataset or args.variant or args.backbone or args.limit:
        selection = json.dumps([args.dataset, args.variant, args.backbone, args.limit]).encode()
        summary_name = f"summary-{hashlib.sha256(selection).hexdigest()[:10]}.json"
    atomic_write(args.output / summary_name, json.dumps(summary, indent=2) + "\n")
    if suite == "efficiency":
        comparisons = []
        for dataset in dict.fromkeys(row["dataset"] for row in summary):
            pair = {row["variant"]: row for row in summary if row["dataset"] == dataset}
            if {"reference", "pdrag"} <= pair.keys():
                reference = pair["reference"]["mean_seconds"]
                pdrag = pair["pdrag"]["mean_seconds"]
                stages = ("total", "trigger", "evidence", "final") if config["datasets"][dataset]["rounds"] > 1 else ("total",)
                comparisons.append({
                    "dataset": dataset,
                    "reference_seconds": {stage: reference[stage] for stage in stages},
                    "pdrag_seconds": {stage: pdrag[stage] for stage in stages},
                    "reduction_percent": {
                        stage: 100 * (reference[stage] - pdrag[stage]) / reference[stage] if reference[stage] else None
                        for stage in stages
                    },
                })
        if comparisons:
            atomic_write(args.output / summary_name.replace("summary", "comparison"),
                         json.dumps(comparisons, indent=2) + "\n")
