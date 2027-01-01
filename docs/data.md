# Data preparation

## Benchmark splits

Download the packed single-hop and multi-hop data referenced by the upstream benchmark setup. Keep these archives out of the repository. [Single-hop archive](https://drive.google.com/file/d/1hn4Om_KkIGJpgG2wJjUu1mpPv9oq8M6G/view?usp=sharing) · [Multi-hop archive](https://drive.google.com/file/d/1xDqaPa8Kpnb95l7nHpwKWsBQUP9Ck7cn/view?usp=sharing)

Use `python -m scripts.prepare_data --single-archive PATH --multi-archive PATH` to copy the required files from the archives and validate them. With unpacked data, arrange the files as below and run `python -m scripts.prepare_data`. To set up only one dataset, add `--dataset DATASET`.

| ID | Dataset | Questions | Path relative to `data/` |
| --- | --- | ---: | --- |
| `twowikihop` | 2WikiMultiHopQA development | 12,576 | `multihop_data/2wikimultihopqa/dev.json` |
| `hotpotqa` | HotpotQA development | 7,405 | `multihop_data/hotpotqa/hotpotqa-dev.json` |
| `iirc` | IIRC development, answerable questions | 954 | `multihop_data/iirc/iirc_train_dev/dev.json` |
| `nq` | Natural Questions open-domain evaluation | 3,610 | `singlehop_data/nq_top10.json` |
| `tq` | TriviaQA open-domain evaluation | 11,313 | `singlehop_data/tq_top10.json` |
| `sq` | SQuAD open-domain evaluation | 7,357 | `singlehop_data/sq_top10.json` |

For 2Wiki, put `id_aliases.json` next to `dev.json`. The alias file has one JSON object per line with `Q_id` and `aliases`. If it is missing from the packed archive, get it from the dataset release, place it next to the development split, and rerun preparation against unpacked files. [2WikiMultiHopQA](https://github.com/Alab-NII/2wikimultihop)

Multi-hop QA expects the original development files. IIRC is flattened in source order and questions with answer type `none` are excluded before sampling. For single-hop QA the packed files supply the questions, reference answers, and ten offline BM25 candidates per question. PD-RAG accesses these candidates after ASRT triggers retrieval, keeping the stored `doc_id` values and candidate order. The BGE reranker uses the original question. SQuAD is evaluated as open-domain QA with its reading-comprehension passage withheld.

The preparation command writes `data/manifests/<dataset>.json` with indices, question IDs, population size and a hash of the ordered population. The supplementary experiments use 500 questions sampled uniformly without replacement with seed 20261013. The local sampling rule is `random.Random(f"{seed}:{dataset}").sample` with indices sorted back into dataset order. This follows the original project's saved manifests for the three ablation datasets and applies the same rule to the other three.

Sample-based suites can also read previously saved question records with `--subset-dir data/ablation_subsets/seed_20261013_n500` for datasets present in that directory. These records preserve the original dataset indices and candidate order. For 2Wiki, provide the same alias file used for the full split.

## Training questions for ASRT calibration

Use the training split corresponding to each evaluation dataset. Export the questions as a JSON array of strings or objects with a `question` field. Use calibration questions disjoint from the evaluation split. The calibration command samples 500 questions from this file and reads only the question text.

## Wikipedia and Elasticsearch

Download the DPR passages built from the December 20, 2018 English Wikipedia snapshot and run Elasticsearch 7.17.9. The index command accepts either the compressed TSV or its extracted version. [DPR](https://github.com/facebookresearch/DPR) · [Elasticsearch 7.17.9 distribution](https://artifacts.elastic.co/downloads/elasticsearch/elasticsearch-7.17.9-linux-x86_64.tar.gz)

```bash
mkdir -p data/dpr
curl -fL https://dl.fbaipublicfiles.com/dpr/wikipedia_split/psgs_w100.tsv.gz \
  -o data/dpr/psgs_w100.tsv.gz

# In a separate shell, run the Elasticsearch binary from its installation directory.
ES_JAVA_OPTS="-Xms4g -Xmx4g" bin/elasticsearch -Ediscovery.type=single-node

# From the PD-RAG repository:
python -m scripts.build_wiki_index --corpus data/dpr/psgs_w100.tsv.gz --index wiki
curl -f http://localhost:9200/wiki/_count
```

The full collection has 21,015,324 passages. The index uses the English analyzer and BM25 on `title` and `txt`. For an interrupted build, repeat the command with `--resume` and the same corpus. Passage IDs are stable. If you already have the compatible `wiki` index, point the runner to it with `--elasticsearch` and `--index`.
