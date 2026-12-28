"""BM25 retrieval over the December 2018 Wikipedia passage index."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Document:
    id: str
    text: str


class BM25:
    def __init__(self, url, index, tokenizer, max_query_tokens):
        from elasticsearch import Elasticsearch

        self.client = Elasticsearch([url], timeout=60, max_retries=2, retry_on_timeout=True)
        self.index = index
        self.tokenizer = tokenizer
        self.max_query_tokens = max_query_tokens

    def search(self, query, count):
        tokens = self.tokenizer.encode(query, add_special_tokens=False)
        if len(tokens) > self.max_query_tokens:
            query = self.tokenizer.decode(tokens[-self.max_query_tokens:], skip_special_tokens=True)
        response = self.client.search(
            index=self.index, search_type="dfs_query_then_fetch",
            body={"size": count, "query": {"multi_match": {
                "query": query, "type": "best_fields", "fields": ["title", "txt"],
                "tie_breaker": 0.5,
            }}},
        )
        return [Document(hit["_id"], hit["_source"]["txt"].strip())
                for hit in response["hits"]["hits"] if hit["_source"].get("txt", "").strip()]
