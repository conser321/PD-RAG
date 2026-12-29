# Reproduction protocol

## Settings

The paper's shared settings are recorded in [configs/paper.json](../configs/paper.json).

| Dataset | STRT threshold | Reasoning rounds | QRSR prefix limit | N | M |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2Wiki | 1.0 | 7 | 25 | 10 | 3 |
| HotpotQA | 0.8 | 7 | 35 | 10 | 3 |
| IIRC | 0.6 | 7 | 35 | 10 | 3 |
| NQ | 0.8 | 1 | Original question | 10 | 3 |
| TriviaQA | 0.8 | 1 | Original question | 10 | 3 |
| SQuAD | 0.8 | 1 | Original question | 10 | 3 |

- Generation uses 10 demonstrations, a 100-token generation cap, and FP16 Llama inference. The prompt templates follow Appendix F and the PD-RAG demonstrations follow Appendix G.
- STRT applies the threshold strictly to the product of full-vocabulary entropy and the maximum attention from a strictly later generated token. Attention uses the mean across final-layer heads. spaCy identifies stop words and sentence boundaries.
- QRSR averages attention from salient tokens in the first sentence with a hit, ranks eligible prefix token positions by the resulting relevance, and restores the selected positions to prompt order. Candidate positions are filtered by the part of speech and stop-word status of the corresponding spaCy words. BM25 uses the last 64 tokens of long queries. The multi-hop QRSR scorer concatenates the original question and the full reformulated query, including when reformulation falls back to the original question. The joint input limit is 512 tokens. Evidence is deduplicated by ID and normalized text before being written to K.
- GRSS uses 20 samples for each strategy, the EOS representation after decoder layer `L // 2`, and `α = 0.001`. The centered log determinant is divided by the number of samples. If K is empty, PD-RAG returns the R candidate. Each greedy candidate and its stochastic strategy samples use the same prompt.
- Single-hop QA uses one STRT decision. An untriggered example returns its initial generation. A triggered example uses the original question to rank the ten offline BM25 candidates and generates one response with the top three passages.

## Comparison suites

The order of rows here matches the experiment commands.

| Table 2 label | Variant | Intervention |
| --- | --- | --- |
| SeaKR | `reference` | Representation-based triggering and ranking with the upstream-style query |
| DRAGIN (BGE) | `dragin_bge` | RIND triggering, QFS for BM25 retrieval and BGE reranking, and SeaKR's dual-strategy selection for multi-hop QA |
| SeaKR (BGE) | `reference_semantic` | BGE evidence ranking with the reference query |
| SeaKR (STRT) | `reference_strt` | STRT trigger with reference retrieval and ranking |
| SeaKR (QRSR) | `reference_qrsr` | Reference trigger, with the highest eligible salience token guiding QRSR |
| PD-RAG | `pdrag` | STRT, QRSR and GRSS |

DRAGIN (BGE) uses the dataset-specific thresholds in the settings table. QFS uses a 25-word limit on 2Wiki and a 35-word limit on the other datasets. RIND and QFS group subwords using tokenizer word boundaries. RIND uses sentence-normalized attention, token entropy and content-word filtering, and QFS selects the highest-attended context groups in source order. DRAGIN (BGE) uses the shared decoding runtime and SeaKR's final decision procedure for multi-hop QA. [DRAGIN implementation](https://github.com/oneal2000/DRAGIN)

The SeaKR implementation uses its original demonstrations, prompt structure, and reasoning- and evidence-based answer comparison. Its uncertainty threshold and query confidence limit are `−6.0` and `0.1`. SeaKR and SeaKR (STRT) score the first three offline candidates for single-hop QA. SeaKR (BGE) uses the BGE reranker on ten offline candidates in single-hop QA. SeaKR (QRSR) uses the reformulated query for BM25, with a 35-token prefix limit in the single-hop comparison.

| Table 5 label | Variant | Intervention |
| --- | --- | --- |
| PD-RAG | `pdrag` | All modules |
| w/o STRT | `without_strt` | Retrieve every round and keep QRSR; use the maximum eligible score when no token passes the threshold |
| w/o Aggregation | `without_aggregation` | Use only the token with the highest salience score for query reformulation |
| w/o Reformulation | `without_reformulation` | Use the original question for both retrieval and reranking |
| w/o Joint | `without_joint` | Use the prefix-condensed query for both BM25 retrieval and BGE reranking |
| w/o Reranking | `without_reranking` | Retain the first three passages in the original retrieval order |
| w/o Dispersion | `without_dispersion` | Use the mean of `−logsumexp(logits)` over generated positions and the same 20 samples per strategy |
| R only | `reasoning_only` | Generate from the reasoning cache |
| K only | `knowledge_only` | Generate with the knowledge-cache strategy, including when its evidence context is empty |

Table 6 (Appendix C) runs PD-RAG at thresholds 0.3 through 1.0 in increments of 0.1. It uses the same 500-question subsets of 2Wiki and HotpotQA as Table 5. Within each dataset the jobs vary only the threshold. The summary reports EM and F1 for each threshold.

The four Appendix D checkpoints are Llama-2-7B, Llama-2-7B-Chat, Llama-3-8B and Llama-3-8B-Instruct. All use the same prompt protocol and shared subsets. To make checkpoint selection repeatable, pass a local immutable checkpoint or `--revision BACKBONE=HF_COMMIT`.

## Results and timing

Every completed job writes `results.jsonl`, `metrics.json` and `run.json` under `<output>/<dataset>/<variant>/<backbone>/`. Threshold sensitivity adds a `threshold-0.3` through `threshold-1.0` subdirectory for each job. `progress.sqlite3` stores completed questions and the run configuration for resumption. The suite summary contains EM and F1 on the 0–1 scale, cumulative inference seconds, and mean per-question timings. The timing stages measure pseudo-reasoning generation and trigger scoring, query processing through evidence-conditioned regeneration, and final answer generation. For simple QA the evidence-conditioned answer itself is counted in final generation. Total inference excludes initialization, dataset loading, offline candidate retrieval, and persistence. Table 3 uses three offline candidates per single-hop SeaKR question and ten per PD-RAG question. Paired efficiency runs write a comparison JSON with percentage reductions for Table 3 and the Table 4 stages. For the Appendix E case study, the result trace records salient positions and their scores, ranked candidate IDs with sigmoid-transformed BGE scores, and the final strategy scores. Benchmark both methods on the same machine and avoid concurrent workloads.

Table 1 uses the full splits for PD-RAG. Published baseline rows follow their cited papers. The manuscript describes locally running ETC on NQ, TriviaQA, and SQuAD. The released ETC repository documents a different dataset matrix, and this checkout has no original ETC configuration or predictions for the three datasets. Run the released implementation in its own environment if you have the matching single-hop settings. To score its predictions, save one JSON object with `dataset_index` and `final_answer` per question, and run `python -m scripts.evaluate_predictions --dataset nq --predictions path/to/predictions.jsonl`. [ETC upstream](https://github.com/WisdomShell/ETC)

## Implementation details needed for a rerun

The repository uses stock vLLM 0.4.2 for decoding and a second copy of the checkpoint for attention and EOS-state extraction. Full-vocabulary entropy uses the logits just before each generated token. Multi-hop GRSS samples with temperature 1.0, top-k 50 and top-p 0.9. After a textual stop or the 100-token limit, the terminal token is replaced with EOS before representation extraction. Results and timings may differ with the decoding runtime, data, and hardware.

The released defaults use a 4,096-token context window, generation seed 42, and the pinned BGE revision carried over from the local configuration. The core package keeps the last prompt tokens when the checkpoint window is exceeded. These are implementation settings for this release. Data preparation records the exact selected indices so any comparison can reuse or verify the same inputs.
