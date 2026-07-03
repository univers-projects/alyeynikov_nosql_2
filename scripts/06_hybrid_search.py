# scripts/06_hybrid_search.py
import os
import re
import logging
import warnings
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from pinecone import Pinecone
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


warnings.filterwarnings("ignore", category=FutureWarning, module="huggingface_hub.file_download")
logging.getLogger("sentence_transformers.SentenceTransformer").setLevel(logging.ERROR)

load_dotenv()

INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "arxiv-papers")
MODEL_NAME = os.getenv("EMBEDDING_MODEL", "allenai/specter2_base")
INPUT_PARQUET = os.getenv("PREPARED_PARQUET", "data/arxiv_subset.parquet")
TOP_K = int(os.getenv("HYBRID_TOP_K", "5"))
CANDIDATE_K = int(os.getenv("HYBRID_CANDIDATE_K", "20"))
RRF_K = int(os.getenv("RRF_K", "60"))
DEFAULT_DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
DEVICE = os.getenv("EMBEDDING_DEVICE", DEFAULT_DEVICE)
MAX_SEQ_LENGTH = int(os.getenv("EMBEDDING_MAX_SEQ_LENGTH", "256"))
RESULT_ABSTRACT_CHARS = int(os.getenv("RESULT_ABSTRACT_CHARS", "220"))
DEMO_QUERIES = [
    query.strip()
    for query in os.getenv(
        "HYBRID_TEST_QUERIES",
        "BERT fine-tuning|"
        "Yann LeCun convolutional networks|"
        "making computers understand human emotions from text",
    ).split("|")
    if query.strip()
]


def require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def clean_text(value: Any) -> str:
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def document_text(row: pd.Series) -> str:
    return " ".join(
        [
            clean_text(row["title"]),
            clean_text(row["abstract"]),
            clean_text(row["authors"]),
            clean_text(row["category"]),
        ]
    )


def encode_query(model: SentenceTransformer, query: str) -> np.ndarray:
    embedding = model.encode(
        query,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(embedding, dtype=np.float32)


def bm25_search(query: str, bm25: BM25Okapi, df: pd.DataFrame, top_k: int) -> list[dict[str, Any]]:
    scores = bm25.get_scores(tokenize(query))
    top_indices = np.argsort(-scores)[:top_k]
    return [
        {
            "id": f"paper_{int(idx)}",
            "rank": rank,
            "score": float(scores[int(idx)]),
            "row_index": int(idx),
            "source": "bm25",
        }
        for rank, idx in enumerate(top_indices, start=1)
        if scores[int(idx)] > 0
    ]


def vector_search(
    query: str,
    model: SentenceTransformer,
    index: Any,
    top_k: int,
) -> list[dict[str, Any]]:
    query_vector = encode_query(model, query).tolist()
    results = index.query(vector=query_vector, top_k=top_k, include_metadata=True)
    matches = getattr(results, "matches", []) or []
    return [
        {
            "id": match.id,
            "rank": rank,
            "score": float(match.score),
            "row_index": int(match.id.replace("paper_", "")),
            "source": "vector",
        }
        for rank, match in enumerate(matches, start=1)
    ]


def reciprocal_rank_fusion(
    ranked_lists: list[list[dict[str, Any]]],
    rrf_k: int,
    top_k: int,
) -> list[dict[str, Any]]:
    scores: dict[str, float] = defaultdict(float)
    best_rows: dict[str, int] = {}
    ranks_by_source: dict[str, dict[str, int]] = defaultdict(dict)

    for ranked_list in ranked_lists:
        for item in ranked_list:
            doc_id = item["id"]
            scores[doc_id] += 1.0 / (rrf_k + item["rank"])
            best_rows[doc_id] = item["row_index"]
            ranks_by_source[doc_id][item["source"]] = item["rank"]

    sorted_ids = sorted(scores, key=scores.get, reverse=True)[:top_k]
    return [
        {
            "id": doc_id,
            "score": scores[doc_id],
            "row_index": best_rows[doc_id],
            "ranks": ranks_by_source[doc_id],
        }
        for doc_id in sorted_ids
    ]


def format_row(df: pd.DataFrame, row_index: int) -> str:
    row = df.iloc[row_index]
    abstract = clean_text(row["abstract"])[:RESULT_ABSTRACT_CHARS]
    return (
        f"Title: {row['title']}\n"
        f"Category: {row['category']} | Year: {row['year']}\n"
        f"Abstract: {abstract}..."
    )


def print_ranked_results(title: str, results: list[dict[str, Any]], df: pd.DataFrame) -> None:
    print(f"\n=== {title} ===")
    if not results:
        print("No results found.")
        return

    for rank, item in enumerate(results[:TOP_K], start=1):
        print(f"\n#{rank} id={item['id']} score={item['score']:.6f}")
        print(format_row(df, item["row_index"]))


def print_rrf_results(title: str, results: list[dict[str, Any]], df: pd.DataFrame) -> None:
    print(f"\n=== {title} ===")
    if not results:
        print("No results found.")
        return

    for rank, item in enumerate(results, start=1):
        ranks = ", ".join(f"{source} rank={rank_value}" for source, rank_value in item["ranks"].items())
        print(f"\n#{rank} id={item['id']} rrf_score={item['score']:.6f} ({ranks})")
        print(format_row(df, item["row_index"]))


def compare_membership(bm25_results: list[dict[str, Any]], vector_results: list[dict[str, Any]], rrf_results: list[dict[str, Any]]) -> None:
    bm25_top = {item["id"] for item in bm25_results[:TOP_K]}
    vector_top = {item["id"] for item in vector_results[:TOP_K]}
    rrf_top = {item["id"] for item in rrf_results[:TOP_K]}
    hybrid_only = sorted(rrf_top - (bm25_top | vector_top))
    print("\n=== Hybrid membership comparison ===")
    print(f"BM25 top ids: {sorted(bm25_top)}")
    print(f"Vector top ids: {sorted(vector_top)}")
    print(f"Hybrid top ids: {sorted(rrf_top)}")
    print(f"Hybrid docs absent from both individual top-5 lists: {hybrid_only}")


def main() -> None:
    df = pd.read_parquet(INPUT_PARQUET).reset_index(drop=True)
    tokenized_corpus = [tokenize(document_text(row)) for _, row in df.iterrows()]
    bm25 = BM25Okapi(tokenized_corpus)

    pc = Pinecone(api_key=require_env("PINECONE_API_KEY"))
    index = pc.Index(INDEX_NAME)
    model = SentenceTransformer(MODEL_NAME, device=DEVICE)
    model.max_seq_length = MAX_SEQ_LENGTH

    print(f"Documents: {len(df)}")
    print(f"Index: {INDEX_NAME}")
    print(f"Model: {MODEL_NAME}")
    print(f"Device: {DEVICE}")
    print(f"Candidate K: {CANDIDATE_K}")
    print(f"RRF k: {RRF_K}")

    for query in DEMO_QUERIES:
        print(f"\n\n######## Query: {query!r} ########")
        bm25_results = bm25_search(query, bm25, df, CANDIDATE_K)
        vector_results = vector_search(query, model, index, CANDIDATE_K)
        hybrid_results = reciprocal_rank_fusion([bm25_results, vector_results], RRF_K, TOP_K)

        print_ranked_results("BM25 top-5", bm25_results, df)
        print_ranked_results("Vector top-5", vector_results, df)
        print_rrf_results("Hybrid RRF top-5", hybrid_results, df)
        compare_membership(bm25_results, vector_results, hybrid_results)


if __name__ == "__main__":
    main()
