# Reproduction protocol

## Settings

The paper's shared settings are recorded in [configs/paper.json](../configs/paper.json).

| Dataset | ASRT threshold | Reasoning rounds | QRSR prefix limit | N | M |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2Wiki | 0.9826 | 7 | 25 | 10 | 3 |
| HotpotQA | 0.8137 | 7 | 35 | 10 | 3 |
| IIRC | 0.6048 | 7 | 35 | 10 | 3 |
| NQ | 0.8256 | 1 | Original question | 10 | 3 |
| TriviaQA | 0.7941 | 1 | Original question | 10 | 3 |
| SQuAD | 0.8073 | 1 | Original question | 10 | 3 |

- Generation uses 10 demonstrations, a 100-token generation cap, and FP16 Llama inference. The prompt templates follow Appendix E and the PD-RAG demonstrations follow Appendix F.
- ASRT uses the product of full-vocabulary entropy and the maximum subsequent attention from the last layer. It excludes stop words and punctuation, normalizes within each step with the median and MAD plus `1e-6`, averages the top two normalized scores, and retrieves when the step score strictly exceeds the threshold. If fewer than two eligible tokens remain, it uses all of them. With no eligible tokens, retrieval is skipped.
- QRSR uses all positions selected by ASRT to rank eligible prefix tokens and restores the selected positions to prefix order. BM25 uses the last 64 tokens of long queries. The multi-hop QRSR scorer concatenates the original question and the full reformulated query, including when reformulation falls back to the original question. The joint input limit is 512 tokens. Evidence is deduplicated by ID and normalized text before being written to K.
- GRSS uses 20 samples for each strategy, the EOS representation after decoder layer `L // 2`, and `α = 0.001`. The centered log determinant is divided by the number of samples. If K is empty, PD-RAG returns the R candidate. Each greedy candidate and its stochastic strategy samples use the same prompt.
- Single-hop QA uses one ASRT decision. An untriggered example returns its initial generation. A triggered example uses the original question to rank the ten offline BM25 candidates and generates one response with the top three passages.

## Comparison suites

The order of rows here matches the experiment commands.

| Table 2 label | Variant | Intervention |
| --- | --- | --- |
| SeaKR | `reference` | Representation-based triggering and ranking with the upstream-style query |
| DRAGIN (BGE) | `dragin_bge` | RIND triggering, QFS for BM25 retrieval and BGE reranking, and SeaKR's dual-strategy selection for multi-hop QA |
| SeaKR (BGE) | `reference_semantic` | BGE evidence ranking with the reference query |
| SeaKR (ASRT) | `reference_asrt` | ASRT trigger with reference retrieval and ranking |
| SeaKR (QRSR) | `reference_qrsr` | Reference trigger, with the highest eligible salience token guiding QRSR |
| PD-RAG | `pdrag` | ASRT, QRSR and GRSS |

DRAGIN (BGE) and the RIND comparison use the raw RIND thresholds recorded separately in the configuration. QFS uses a 25-word limit on 2Wiki and a 35-word limit on the other datasets. RIND and QFS group subwords using tokenizer word boundaries. RIND uses sentence-normalized attention, token entropy and content-word filtering, and QFS selects the highest-attended context groups in source order. DRAGIN (BGE) uses the shared decoding runtime and SeaKR's final decision procedure for multi-hop QA. [DRAGIN implementation](https://github.com/oneal2000/DRAGIN)

The SeaKR implementation uses its original demonstrations, prompt structure, and reasoning- and evidence-based answer comparison. Its uncertainty threshold and query confidence limit are `−6.0` and `0.1`. SeaKR and SeaKR (ASRT) score the first three offline candidates for single-hop QA. SeaKR (BGE) uses the BGE reranker on ten offline candidates in single-hop QA. SeaKR (QRSR) reformulates the query only for multi-hop QA. In single-hop QA, it uses the same offline candidates and original-question reranking as SeaKR (BGE).

| Table 5 label | Variant | Intervention |
| --- | --- | --- |
| PD-RAG | `pdrag` | All modules |
| w/o Triggering | `without_triggering` | Retrieve at every opportunity |
| w/o Normalization | `without_normalization` | Average the two highest raw scores using the calibrated threshold |
| w/o Top-\(m\) | `without_top_m` | Use only the highest normalized score and its token position, with the calibrated threshold |
| w/o Calibration | `without_calibration` | Use thresholds 2.0 for 2Wiki and 1.6 for HotpotQA and NQ |
| w/o Aggregation | `without_aggregation` | Use only the token with the highest salience score for query reformulation |
| w/o Reformulation | `without_reformulation` | Use the original question for both retrieval and reranking |
| w/o Joint | `without_joint` | Use the prefix-condensed query for both BM25 retrieval and BGE reranking |
| w/o Reranking | `without_reranking` | Retain the first three passages in the original retrieval order |
| w/o Dispersion | `without_dispersion` | Use the mean of `−logsumexp(logits)` over generated positions and the same 20 samples per strategy |
| R only | `reasoning_only` | Generate from the reasoning cache |
| K only | `knowledge_only` | Generate with the knowledge-cache strategy, including when its evidence context is empty |

## Calibration and sensitivity

Table 6 thresholds are the 70th percentiles of the valid step scores on 500 separately sampled training questions per dataset. The calibration command generates only pseudo-reasoning, appends each step to the reasoning cache and stops at the answer cue or round limit. It writes scores for each `m` to `data/calibration/<dataset>.json`. The calibration sampler defaults to seed `20261013`.

Table 7 compares ASRT and RIND within PD-RAG. RIND continues from the triggering position and may retrieve more than once within a multi-hop reasoning step. The output reports EM, F1, average retrievals and average inference time.

Table 8 sweeps `m=1…5` at a 30% target rate. Table 9 sweeps target rates from 10% to 60% at `m=2`. The runner takes the corresponding quantile of the fixed calibration score file for each setting. Both sweeps use the same 500 evaluation questions per dataset as Table 5 on 2Wiki, HotpotQA and NQ.

Table 10 uses the Table 6 thresholds calibrated with Llama-2-7B-Chat for all four backbones.

## Results and timing

Every completed job writes `results.jsonl`, `metrics.json` and `run.json` under `<output>/<dataset>/<variant>/<backbone>/`. The sensitivity suites add an `m-*` or `rho-*` subdirectory for each job. `progress.sqlite3` stores completed questions and the run configuration for resumption. The suite summary contains EM and F1 on the 0–1 scale, cumulative inference seconds, and mean per-question timings. The timing stages measure pseudo-reasoning generation and trigger scoring, query processing through evidence-conditioned regeneration, and final answer generation. For simple QA the evidence-conditioned answer itself is counted in final generation. Total inference excludes initialization, dataset loading, offline candidate retrieval, and persistence. Table 3 uses three offline candidates per single-hop SeaKR question and ten per PD-RAG question. Paired efficiency runs write a comparison JSON with percentage reductions for Table 3 and the Table 4 stages. For the Appendix D case study, the result trace records salient positions and their scores, ranked candidate IDs with sigmoid-transformed BGE scores, and the final strategy scores. Benchmark both methods on the same machine and avoid concurrent workloads.

Table 1 uses the full splits for PD-RAG. Published baseline rows follow their cited papers. The manuscript describes locally running ETC on NQ, TriviaQA, and SQuAD. The released ETC repository documents a different dataset matrix, and this checkout has no original ETC configuration or predictions for the three datasets. Run the released implementation in its own environment if you have the matching single-hop settings. To score its predictions, save one JSON object with `dataset_index` and `final_answer` per question, and run `python -m scripts.evaluate_predictions --dataset nq --predictions path/to/predictions.jsonl`. [ETC upstream](https://github.com/WisdomShell/ETC)

## Implementation details needed for a rerun

The repository uses stock vLLM 0.4.2 for decoding and a second copy of the checkpoint for attention and EOS-state extraction. Full-vocabulary entropy uses the logits just before each generated token. Multi-hop GRSS samples with temperature 1.0, top-k 50 and top-p 0.9. After a textual stop or the 100-token limit, the terminal token is replaced with EOS before representation extraction. Results and timings may differ with the decoding runtime, data, and hardware.

The released defaults use a 4,096-token context window, generation seed 42, and the pinned BGE revision carried over from the local configuration. The core package keeps the last prompt tokens when the checkpoint window is exceeded. These are implementation settings for this release. Data preparation records the exact selected indices so any comparison can reuse or verify the same inputs.
