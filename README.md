# PD-RAG

**Efficient Adaptive Retrieval-Augmented Generation Driven by Phased Decision-Making**

PD-RAG uses three decisions during open-domain question answering.

- **ASRT** combines predictive entropy and subsequent attention, normalizes token salience within each step, and compares the mean of the top two scores with a calibrated threshold.
- **QRSR** uses salient positions to reformulate the query, retrieves passages with BM25, and refines evidence with a BGE cross-encoder.
- **GRSS** uses the geometric dispersion of sampled EOS states to choose between an answer from the reasoning cache and one from the knowledge cache.

## Setup

Run the paper configuration on Linux x86-64 with two CUDA-visible GPUs. The paper used two RTX 4090 GPUs and FP16 inference. This implementation uses the first visible GPU for vLLM decoding and the second for model forward passes. The cross-encoder defaults to CPU.

```bash
conda env create -f environment.yml
conda activate pdrag
python -m pip install -e .
python -m pip install   https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.7.1/en_core_web_sm-3.7.1-py3-none-any.whl
python -m pip check
```

The pinned Python dependencies are in [requirements.txt](requirements.txt). Obtain access to the four Meta checkpoints listed in [configs/paper.json](configs/paper.json), then authenticate with Hugging Face or point the runner to local copies with `--model BACKBONE=PATH`.

## Prepare data

Use the designated benchmark splits and the December 20, 2018 English Wikipedia passage collection. Single-hop splits contain ten offline candidate passages per question. The evaluation data, the full directory layout, and the indexing commands are in [docs/data.md](docs/data.md). Once the benchmark archives are available, validate the split sizes and generate the shared sample manifests.

```bash
python -m scripts.prepare_data --single-archive /path/to/singlehop_data.zip \
  --multi-archive /path/to/multihop_data.zip

python -m scripts.build_wiki_index --corpus data/dpr/psgs_w100.tsv.gz
```

## Run experiments

| Paper | Entry point | Coverage |
| --- | --- | --- |
| Table 1 | `python -m experiments.run_main` | PD-RAG on the full evaluation splits of six datasets |
| Table 2 | `python -m experiments.run_design_validation --manifest-dir data/manifests` | Six configurations, including DRAGIN (BGE), on six 500-question subsets |
| Tables 3–4 | `python -m experiments.run_efficiency --manifest-dir data/manifests` | Paired end-to-end times and stage times |
| Table 5 | `python -m experiments.run_ablation --manifest-dir data/manifests` | Multi-hop ablations on 2Wiki and HotpotQA, applicable variants on NQ |
| Table 6 | `python -m experiments.run_calibration --dataset DATASET --training-file PATH` | Label-free calibration on 500 training questions |
| Table 7 | `python -m experiments.run_trigger_comparison --manifest-dir data/manifests` | ASRT and RIND on 2Wiki, HotpotQA and NQ |
| Table 8 | `python -m experiments.run_salient_token_sensitivity --manifest-dir data/manifests` | Top-`m` from 1 to 5 |
| Table 9 | `python -m experiments.run_threshold_sensitivity --manifest-dir data/manifests` | Target trigger rates from 10% to 60% |
| Table 10 | `python -m experiments.run_backbones --manifest-dir data/manifests` | Four Llama backbones on 2Wiki, HotpotQA, and NQ |

Default evaluations use the thresholds in Table 6. Generate the training-split calibration files before running Tables 8 and 9.

Add `--dry-run` to inspect the selected jobs without data or GPU dependencies. To verify the inference environment and Elasticsearch index on one question, use the following command.

```bash
python -m experiments.run_main --dataset hotpotqa --limit 1 --output outputs/smoke
```

For Llama models stored locally, add `--model llama2_chat=/path/to/Llama-2-7b-chat-hf`. To target a custom Elasticsearch instance, use `--elasticsearch http://localhost:9201 --index wiki`. Runs resume from the question checkpoint when rerun with the same arguments. See [docs/reproduction.md](docs/reproduction.md) for variants, data selection, timing, and the assumptions that affect comparisons with the paper.

## Repository layout

- `pdrag/` contains the inference workflow, scoring modules, prompt templates, and evaluation metrics.
- `experiments/` contains the experiment entry points and shared runner.
- `configs/paper.json` is the experiment configuration, including the hyperparameters for each dataset.
- `scripts/` contains data verification, index construction, and offline evaluation of external predictions.
- `docs/` contains the detailed reproduction instructions and upstream credits.

The project license and attribution are in [LICENSE](LICENSE) and [docs/attribution.md](docs/attribution.md).
