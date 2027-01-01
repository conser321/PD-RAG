"""Table 6 calibration and score files for the Appendix C sensitivity experiments."""

import argparse
from pathlib import Path

from pdrag.calibration import calibration_settings, empirical_quantile, step_scores, training_questions
from pdrag.data import read_json
from pdrag.prompts import Prompts
from .runner import ALL, DEFAULT_CONFIG, SALIENT_TOKEN_COUNTS, atomic_write, dump, salience_runtime, sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=ALL, required=True)
    parser.add_argument("--training-file", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=Path("data/calibration"))
    parser.add_argument("--model")
    parser.add_argument("--revision")
    parser.add_argument("--scoring-device", default="cuda:1")
    parser.add_argument("--vllm-memory-fraction", type=float, default=0.92)
    args = parser.parse_args()

    config = read_json(args.config)
    checkpoint = args.model or config["backbones"]["llama2_chat"]
    settings = calibration_settings(args.dataset, config, checkpoint, args.revision)
    questions = training_questions(args.training_file, settings["num_questions"], settings["seed"])
    generator, asrt = salience_runtime(args, config, checkpoint, args.revision)
    prompts = Prompts(args.dataset, config["generation"]["n_shot"])
    scores = step_scores(questions, settings["rounds"], prompts, generator, asrt, SALIENT_TOKEN_COUNTS)
    asrt_settings = config["asrt"]
    threshold = empirical_quantile(scores[str(asrt_settings["m"])], 1 - asrt_settings["rho"])
    artifact = {"settings": settings, "training_sha256": sha256_file(args.training_file),
                "m": asrt_settings["m"], "rho": asrt_settings["rho"], "threshold": threshold,
                "valid_steps": len(scores[str(asrt_settings["m"])]), "scores": scores}
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output / f"{args.dataset}.json"
    atomic_write(output, dump(artifact) + "\n")
    print(f"{args.dataset}: {artifact['valid_steps']} valid steps, threshold {threshold:.4f}")


if __name__ == "__main__":
    main()
