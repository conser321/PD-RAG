"""Build an Elasticsearch BM25 index from the DPR December 2018 Wikipedia TSV."""

import argparse
import csv
import gzip
from pathlib import Path


def source_rows(path):
    open_source = gzip.open if path.suffix == ".gz" else open
    with open_source(path, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fields = set(reader.fieldnames or ())
        if not {"id", "title", "text"} <= fields:
            raise ValueError(f"Expected id, title, text in the Wikipedia TSV header, got {fields}")
        for row in reader:
            if row["id"] is None or row["title"] is None or row["text"] is None:
                raise ValueError(f"Malformed Wikipedia record near line {reader.line_num}")
            yield row


def actions(rows, index):
    for row in rows:
        yield {"_index": index, "_id": row["id"], "_source": {"title": row["title"], "txt": row["text"]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--elasticsearch", default="http://localhost:9200")
    parser.add_argument("--index", default="wiki")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--resume", action="store_true", help="Reindex the corpus into an existing compatible index")
    args = parser.parse_args()

    from elasticsearch import Elasticsearch, helpers

    rows = source_rows(args.corpus)
    first = next(rows, None)
    if first is None:
        raise ValueError("The Wikipedia TSV has no passage records")

    client = Elasticsearch([args.elasticsearch], timeout=100, max_retries=3, retry_on_timeout=True)
    exists = client.indices.exists(index=args.index)
    if exists and not args.resume:
        raise SystemExit(f"Index already exists: {args.index}. Use a new index or pass --resume.")
    if not exists:
        client.indices.create(index=args.index, body={
            "settings": {"number_of_shards": args.shards, "number_of_replicas": 0, "refresh_interval": "-1"},
            "mappings": {"properties": {
                "title": {"type": "text", "analyzer": "english", "similarity": "BM25"},
                "txt": {"type": "text", "analyzer": "english", "similarity": "BM25"},
            }},
        })
    from itertools import chain

    for count, _ in enumerate(helpers.streaming_bulk(
        client, actions(chain((first,), rows), args.index), chunk_size=2000, max_retries=3,
    ), 1):
        if count % 100000 == 0:
            print(f"Indexed {count:,} passages", flush=True)
    client.indices.put_settings(index=args.index, body={"index": {"refresh_interval": "1s"}})
    client.indices.refresh(index=args.index)
    print(f"{args.index}: {client.count(index=args.index)['count']:,} searchable passages")


if __name__ == "__main__":
    main()
