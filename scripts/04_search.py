# scripts/04_search.py
import os
import logging
import warnings
from typing import Any

import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer


warnings.filterwarnings("ignore", category=FutureWarning, module="huggingface_hub.file_download")
logging.getLogger("sentence_transformers.SentenceTransformer").setLevel(logging.ERROR)

load_dotenv()

INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "arxiv-papers")
MODEL_NAME = os.getenv("EMBEDDING_MODEL", "allenai/specter2_base")
INPUT_PARQUET = os.getenv("PREPARED_PARQUET", "data/arxiv_subset.parquet")
INPUT_EMBEDDINGS = os.getenv("EMBEDDING_OUTPUT", "embeddings/embeddings.npy")
TOP_K = int(os.getenv("SEARCH_TOP_K", "5"))
QUERY = os.getenv("SEARCH_QUERY", "teaching machines to recognize objects in pictures")
RECENT_QUERY = os.getenv("SEARCH_FILTER_QUERY", "reinforcement learning")
FILTER_CATEGORY = os.getenv("SEARCH_FILTER_CATEGORY", "cs.LG")
FILTER_YEAR_WINDOW = int(os.getenv("SEARCH_FILTER_YEAR_WINDOW", "5"))
OLD_YEAR_CUTOFF = int(os.getenv("SEARCH_OLD_YEAR_CUTOFF", "2015"))
RESULT_ABSTRACT_CHARS = int(os.getenv("RESULT_ABSTRACT_CHARS", "300"))
DEFAULT_DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
DEVICE = os.getenv("EMBEDDING_DEVICE", DEFAULT_DEVICE)
MAX_SEQ_LENGTH = int(os.getenv("EMBEDDING_MAX_SEQ_LENGTH", "256"))


def require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def encode_query(model: SentenceTransformer, query: str) -> np.ndarray:
    embedding = model.encode(
        query,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(embedding, dtype=np.float32)


def print_pinecone_results(title: str, results: Any) -> None:
    print(f"\n=== {title} ===")
    matches = getattr(results, "matches", []) or []
    if not matches:
        print("No results found.")
        return

    for rank, match in enumerate(matches, start=1):
        metadata = match.metadata or {}
        print(f"\n#{rank} score={match.score:.6f} id={match.id}")
        print(f"Title: {metadata.get('title', '')}")
        print(f"Category: {metadata.get('category', '')} | Year: {metadata.get('year', '')}")
        print(f"Abstract: {metadata.get('abstract', '')[:RESULT_ABSTRACT_CHARS]}...")


def print_local_results(title: str, indices: np.ndarray, scores: np.ndarray, df: pd.DataFrame) -> None:
    print(f"\n=== {title} ===")
    for rank, idx in enumerate(indices, start=1):
        row = df.iloc[int(idx)]
        print(f"\n#{rank} score={scores[int(idx)]:.6f} id=paper_{int(idx)}")
        print(f"Title: {row['title']}")
        print(f"Category: {row['category']} | Year: {row['year']}")
        print(f"Abstract: {str(row['abstract'])[:RESULT_ABSTRACT_CHARS]}...")


def compare_local_metrics(query_embedding: np.ndarray, df: pd.DataFrame) -> None:
    embeddings = np.load(INPUT_EMBEDDINGS, mmap_mode="r")

    cosine_scores = embeddings @ query_embedding
    dot_scores = embeddings @ query_embedding
    l2_distances = np.linalg.norm(embeddings - query_embedding, axis=1)
    l2_scores = -l2_distances

    cosine_top = np.argsort(-cosine_scores)[:TOP_K]
    dot_top = np.argsort(-dot_scores)[:TOP_K]
    l2_top = np.argsort(l2_distances)[:TOP_K]

    print_local_results("Local cosine similarity top-5", cosine_top, cosine_scores, df)
    print_local_results("Local dot product top-5", dot_top, dot_scores, df)
    print_local_results("Local L2 distance top-5 (score = -distance)", l2_top, l2_scores, df)

    print("\n=== Metric comparison ===")
    print(f"Cosine top ids: {[f'paper_{int(i)}' for i in cosine_top]}")
    print(f"Dot product top ids: {[f'paper_{int(i)}' for i in dot_top]}")
    print(f"L2 top ids: {[f'paper_{int(i)}' for i in l2_top]}")
    print(f"Cosine and dot product top-5 identical: {np.array_equal(cosine_top, dot_top)}")
    print(f"Cosine and L2 top-5 identical: {np.array_equal(cosine_top, l2_top)}")


def main() -> None:
    pc = Pinecone(api_key=require_env("PINECONE_API_KEY"))
    index = pc.Index(INDEX_NAME)

    model = SentenceTransformer(MODEL_NAME, device=DEVICE)
    model.max_seq_length = MAX_SEQ_LENGTH
    df = pd.read_parquet(INPUT_PARQUET).reset_index(drop=True)

    query_embedding = encode_query(model, QUERY)

    semantic_results = index.query(
        vector=query_embedding.tolist(),
        top_k=TOP_K,
        include_metadata=True,
    )
    print_pinecone_results(f"Semantic search: {QUERY!r}", semantic_results)

    recent_cutoff = int(df["year"].max()) - FILTER_YEAR_WINDOW
    filtered_recent = index.query(
        vector=encode_query(model, RECENT_QUERY).tolist(),
        top_k=TOP_K,
        include_metadata=True,
        filter={"category": {"$eq": FILTER_CATEGORY}, "year": {"$gte": recent_cutoff}},
    )
    print_pinecone_results(
        f"Filtered search A: {RECENT_QUERY!r}, category={FILTER_CATEGORY}, year>={recent_cutoff}",
        filtered_recent,
    )

    filtered_old = index.query(
        vector=query_embedding.tolist(),
        top_k=TOP_K,
        include_metadata=True,
        filter={"year": {"$lte": OLD_YEAR_CUTOFF}},
    )
    print_pinecone_results(f"Filtered search B: any category, year<={OLD_YEAR_CUTOFF}", filtered_old)

    print("\n=== Filter comparison ===")
    print(
        "Filter A restricts results to cs.LG and the last five years available in this subset. "
        "Because the prepared subset contains only 2007 records, the cutoff is computed from "
        "the dataset itself instead of the current calendar year."
    )
    print(
        "Filter B is broad for this subset because every prepared record has year 2007, "
        "so it behaves close to plain semantic search while still demonstrating metadata filtering."
    )

    compare_local_metrics(query_embedding, df)


if __name__ == "__main__":
    main()
