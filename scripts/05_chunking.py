# scripts/05_chunking.py
import os
import re
import time
import logging
import warnings
from typing import Any

import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from pinecone.core.client.exceptions import PineconeApiException
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


warnings.filterwarnings("ignore", category=FutureWarning, module="huggingface_hub.file_download")
logging.getLogger("sentence_transformers.SentenceTransformer").setLevel(logging.ERROR)

load_dotenv()

INPUT_PARQUET = os.getenv("PREPARED_PARQUET", "data/arxiv_subset.parquet")
MODEL_NAME = os.getenv("EMBEDDING_MODEL", "allenai/specter2_base")
VECTOR_DIM = int(os.getenv("VECTOR_DIM", "768"))
FIXED_INDEX_NAME = os.getenv("PINECONE_FIXED_CHUNKS_INDEX", "arxiv-chunks-fixed")
SEMANTIC_INDEX_NAME = os.getenv("PINECONE_SEMANTIC_CHUNKS_INDEX", "arxiv-chunks-semantic")
PINECONE_CLOUD = os.getenv("PINECONE_CLOUD", "aws")
PINECONE_REGION = os.getenv("PINECONE_REGION", "us-east-1")
METRIC = os.getenv("PINECONE_METRIC", "cosine")
TOP_DOCS = int(os.getenv("CHUNK_TOP_DOCS", "30"))
FIXED_CHUNK_WORDS = int(os.getenv("FIXED_CHUNK_WORDS", "80"))
FIXED_OVERLAP_WORDS = int(os.getenv("FIXED_OVERLAP_WORDS", "20"))
SEMANTIC_MAX_WORDS = int(os.getenv("SEMANTIC_MAX_WORDS", "90"))
EMBEDDING_BATCH_SIZE = int(os.getenv("CHUNK_EMBEDDING_BATCH_SIZE", "2"))
PINECONE_BATCH_SIZE = int(os.getenv("PINECONE_BATCH_SIZE", "100"))
DEFAULT_DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
DEVICE = os.getenv("EMBEDDING_DEVICE", DEFAULT_DEVICE)
MAX_SEQ_LENGTH = int(os.getenv("EMBEDDING_MAX_SEQ_LENGTH", "256"))
CHUNK_SEARCH_TOP_K = int(os.getenv("CHUNK_SEARCH_TOP_K", "5"))
METADATA_ARXIV_ID_CHARS = int(os.getenv("METADATA_ARXIV_ID_CHARS", "100"))
METADATA_TITLE_CHARS = int(os.getenv("METADATA_TITLE_CHARS", "300"))
METADATA_CHUNK_TEXT_CHARS = int(os.getenv("METADATA_CHUNK_TEXT_CHARS", "1000"))
METADATA_CATEGORY_CHARS = int(os.getenv("METADATA_CATEGORY_CHARS", "50"))
RESULT_CHUNK_CHARS = int(os.getenv("RESULT_CHUNK_CHARS", "350"))
TEST_QUERIES = [
    query.strip()
    for query in os.getenv(
        "CHUNK_TEST_QUERIES",
        "topological quantum computation with anyons|"
        "neural networks for regression and learning|"
        "galaxy evolution and star formation",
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


def truncate(value: Any, limit: int) -> str:
    return clean_text(value)[:limit]


def is_index_ready(pc: Pinecone, index_name: str) -> bool:
    status = pc.describe_index(index_name).status
    if isinstance(status, dict):
        return bool(status.get("ready"))
    return bool(getattr(status, "ready", False))


def ensure_index(pc: Pinecone, index_name: str) -> None:
    if index_name in pc.list_indexes().names():
        print(f"Index already exists: {index_name}")
        return

    print(
        f"Creating index {index_name} "
        f"(dimension={VECTOR_DIM}, metric={METRIC}, cloud={PINECONE_CLOUD}, region={PINECONE_REGION})"
    )
    try:
        pc.create_index(
            name=index_name,
            dimension=VECTOR_DIM,
            metric=METRIC,
            spec=ServerlessSpec(cloud=PINECONE_CLOUD, region=PINECONE_REGION),
        )
    except PineconeApiException as exc:
        message = str(exc)
        if "free plan" in message and PINECONE_REGION.startswith("eu-"):
            raise RuntimeError(
                "Pinecone free plan does not support this European serverless region. "
                "Set PINECONE_REGION=us-east-1 in .env, or upgrade the Pinecone plan "
                f"to create an index in {PINECONE_CLOUD}/{PINECONE_REGION}."
            ) from exc
        raise

    while not is_index_ready(pc, index_name):
        print(f"Waiting for index to be ready: {index_name}")
        time.sleep(2)


def fixed_size_chunks(text: str, chunk_words: int, overlap_words: int) -> list[str]:
    words = clean_text(text).split()
    if not words:
        return []
    if overlap_words >= chunk_words:
        raise ValueError("FIXED_OVERLAP_WORDS must be smaller than FIXED_CHUNK_WORDS")

    step = chunk_words - overlap_words
    chunks = []
    for start in range(0, len(words), step):
        chunk = words[start : start + chunk_words]
        if chunk:
            chunks.append(" ".join(chunk))
        if start + chunk_words >= len(words):
            break
    return chunks


def split_sentences(text: str) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", clean_text(text))
    return [sentence.strip() for sentence in sentences if sentence.strip()]


def semantic_chunks(text: str, max_words: int) -> list[str]:
    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    for sentence in split_sentences(text):
        sentence_words = sentence.split()
        if current and current_words + len(sentence_words) > max_words:
            chunks.append(" ".join(current))
            current = []
            current_words = 0

        if len(sentence_words) > max_words:
            chunks.extend(fixed_size_chunks(sentence, max_words, 0))
            continue

        current.append(sentence)
        current_words += len(sentence_words)

    if current:
        chunks.append(" ".join(current))
    return chunks


def select_longest_abstracts(df: pd.DataFrame) -> pd.DataFrame:
    word_counts = df["abstract"].astype(str).str.split().str.len()
    selected = df.assign(abstract_words=word_counts).nlargest(TOP_DOCS, "abstract_words")
    return selected.reset_index(names="paper_position")


def build_chunk_rows(df: pd.DataFrame, strategy: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        if strategy == "fixed":
            chunks = fixed_size_chunks(row["abstract"], FIXED_CHUNK_WORDS, FIXED_OVERLAP_WORDS)
        elif strategy == "semantic":
            chunks = semantic_chunks(row["abstract"], SEMANTIC_MAX_WORDS)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        for chunk_number, chunk_text in enumerate(chunks):
            rows.append(
                {
                    "id": f"{strategy}_{int(row['paper_position'])}_{chunk_number}",
                    "arxiv_id": row["id"],
                    "title": row["title"],
                    "chunk_text": chunk_text,
                    "chunk_number": chunk_number,
                    "year": int(row["year"]),
                    "category": row["category"],
                }
            )
    return rows


def embed_texts(model: SentenceTransformer, texts: list[str]) -> np.ndarray:
    embeddings: list[np.ndarray] = []
    for start in tqdm(range(0, len(texts), EMBEDDING_BATCH_SIZE), desc="Embedding chunks"):
        batch = texts[start : start + EMBEDDING_BATCH_SIZE]
        batch_embeddings = model.encode(
            batch,
            batch_size=EMBEDDING_BATCH_SIZE,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        embeddings.append(np.asarray(batch_embeddings, dtype=np.float32))
        if DEVICE == "mps":
            torch.mps.empty_cache()
    return np.vstack(embeddings) if embeddings else np.empty((0, VECTOR_DIM), dtype=np.float32)


def to_pinecone_vector(row: dict[str, Any], vector: np.ndarray) -> dict[str, Any]:
    return {
        "id": row["id"],
        "values": vector.astype(float).tolist(),
        "metadata": {
            "arxiv_id": truncate(row["arxiv_id"], METADATA_ARXIV_ID_CHARS),
            "title": truncate(row["title"], METADATA_TITLE_CHARS),
            "chunk_text": truncate(row["chunk_text"], METADATA_CHUNK_TEXT_CHARS),
            "chunk_number": int(row["chunk_number"]),
            "year": int(row["year"]),
            "category": truncate(row["category"], METADATA_CATEGORY_CHARS),
        },
    }


def upload_chunks(pc: Pinecone, index_name: str, rows: list[dict[str, Any]], vectors: np.ndarray) -> None:
    index = pc.Index(index_name)
    for start in tqdm(range(0, len(rows), PINECONE_BATCH_SIZE), desc=f"Uploading {index_name}"):
        end = min(start + PINECONE_BATCH_SIZE, len(rows))
        batch = [to_pinecone_vector(rows[i], vectors[i]) for i in range(start, end)]
        index.upsert(vectors=batch)
    stats = index.describe_index_stats()
    print(f"{index_name} vector count: {stats.total_vector_count}")


def print_chunk_results(title: str, results: Any) -> None:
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
        print(f"Chunk #{metadata.get('chunk_number', '')}: {metadata.get('chunk_text', '')[:RESULT_CHUNK_CHARS]}...")


def search_chunks(pc: Pinecone, model: SentenceTransformer) -> None:
    fixed_index = pc.Index(FIXED_INDEX_NAME)
    semantic_index = pc.Index(SEMANTIC_INDEX_NAME)

    for query in TEST_QUERIES:
        query_embedding = model.encode(
            query,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        query_vector = np.asarray(query_embedding, dtype=np.float32).tolist()
        fixed_results = fixed_index.query(vector=query_vector, top_k=CHUNK_SEARCH_TOP_K, include_metadata=True)
        semantic_results = semantic_index.query(vector=query_vector, top_k=CHUNK_SEARCH_TOP_K, include_metadata=True)
        print_chunk_results(f"Fixed chunks search: {query!r}", fixed_results)
        print_chunk_results(f"Semantic chunks search: {query!r}", semantic_results)


def main() -> None:
    pc = Pinecone(api_key=require_env("PINECONE_API_KEY"))
    ensure_index(pc, FIXED_INDEX_NAME)
    ensure_index(pc, SEMANTIC_INDEX_NAME)

    df = pd.read_parquet(INPUT_PARQUET)
    selected = select_longest_abstracts(df)
    print(f"Selected longest abstracts: {len(selected)}")
    print(
        "Word count range: "
        f"{int(selected['abstract_words'].min())}-{int(selected['abstract_words'].max())}"
    )

    fixed_rows = build_chunk_rows(selected, "fixed")
    semantic_rows = build_chunk_rows(selected, "semantic")
    print(f"Fixed chunks: {len(fixed_rows)}")
    print(f"Semantic chunks: {len(semantic_rows)}")

    model = SentenceTransformer(MODEL_NAME, device=DEVICE)
    model.max_seq_length = MAX_SEQ_LENGTH
    print(f"Model: {MODEL_NAME}")
    print(f"Device: {DEVICE}")
    print(f"Max sequence length: {MAX_SEQ_LENGTH}")
    print(f"Embedding batch size: {EMBEDDING_BATCH_SIZE}")

    fixed_vectors = embed_texts(model, [row["chunk_text"] for row in fixed_rows])
    semantic_vectors = embed_texts(model, [row["chunk_text"] for row in semantic_rows])

    upload_chunks(pc, FIXED_INDEX_NAME, fixed_rows, fixed_vectors)
    upload_chunks(pc, SEMANTIC_INDEX_NAME, semantic_rows, semantic_vectors)
    search_chunks(pc, model)


if __name__ == "__main__":
    main()
