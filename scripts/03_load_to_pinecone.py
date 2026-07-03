# scripts/03_load_to_pinecone.py
import os
import time
from typing import Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from pinecone.core.client.exceptions import PineconeApiException
from tqdm import tqdm


load_dotenv()

INPUT_PARQUET = os.getenv("PREPARED_PARQUET", "data/arxiv_subset.parquet")
INPUT_EMBEDDINGS = os.getenv("EMBEDDING_OUTPUT", "embeddings/embeddings.npy")
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "arxiv-papers")
VECTOR_DIM = int(os.getenv("VECTOR_DIM", "768"))
BATCH_SIZE = int(os.getenv("PINECONE_BATCH_SIZE", "200"))
PINECONE_CLOUD = os.getenv("PINECONE_CLOUD", "aws")
PINECONE_REGION = os.getenv("PINECONE_REGION", "us-east-1")
METRIC = os.getenv("PINECONE_METRIC", "cosine")
METADATA_ARXIV_ID_CHARS = int(os.getenv("METADATA_ARXIV_ID_CHARS", "100"))
METADATA_TITLE_CHARS = int(os.getenv("METADATA_TITLE_CHARS", "300"))
METADATA_ABSTRACT_CHARS = int(os.getenv("METADATA_ABSTRACT_CHARS", "500"))
METADATA_AUTHORS_CHARS = int(os.getenv("METADATA_AUTHORS_CHARS", "200"))
METADATA_CATEGORY_CHARS = int(os.getenv("METADATA_CATEGORY_CHARS", "50"))


def require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def truncate(value: Any, limit: int) -> str:
    if pd.isna(value):
        return ""
    return str(value).replace("\n", " ").strip()[:limit]


def ensure_index(pc: Pinecone) -> None:
    existing_indexes = pc.list_indexes().names()
    if INDEX_NAME in existing_indexes:
        print(f"Index already exists: {INDEX_NAME}")
        return

    print(
        f"Creating index {INDEX_NAME} "
        f"(dimension={VECTOR_DIM}, metric={METRIC}, cloud={PINECONE_CLOUD}, region={PINECONE_REGION})"
    )
    try:
        pc.create_index(
            name=INDEX_NAME,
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

    while not is_index_ready(pc):
        print("Waiting for index to be ready...")
        time.sleep(2)


def is_index_ready(pc: Pinecone) -> bool:
    status = pc.describe_index(INDEX_NAME).status
    if isinstance(status, dict):
        return bool(status.get("ready"))
    return bool(getattr(status, "ready", False))


def build_vector(row: pd.Series, vector: np.ndarray, position: int) -> dict[str, Any]:
    return {
        "id": f"paper_{position}",
        "values": vector.astype(float).tolist(),
        "metadata": {
            "arxiv_id": truncate(row["id"], METADATA_ARXIV_ID_CHARS),
            "title": truncate(row["title"], METADATA_TITLE_CHARS),
            "abstract": truncate(row["abstract"], METADATA_ABSTRACT_CHARS),
            "authors": truncate(row["authors"], METADATA_AUTHORS_CHARS),
            "year": int(row["year"]),
            "category": truncate(row["category"], METADATA_CATEGORY_CHARS),
        },
    }


def main() -> None:
    api_key = require_env("PINECONE_API_KEY")
    pc = Pinecone(api_key=api_key)
    ensure_index(pc)

    df = pd.read_parquet(INPUT_PARQUET).reset_index(drop=True)
    embeddings = np.load(INPUT_EMBEDDINGS, mmap_mode="r")

    if len(df) != len(embeddings):
        raise ValueError(f"Row count mismatch: parquet={len(df)}, embeddings={len(embeddings)}")
    if embeddings.ndim != 2 or embeddings.shape[1] != VECTOR_DIM:
        raise ValueError(f"Expected embeddings shape (*, {VECTOR_DIM}), got {embeddings.shape}")

    index = pc.Index(INDEX_NAME)

    for start in tqdm(range(0, len(df), BATCH_SIZE), desc="Uploading to Pinecone"):
        end = min(start + BATCH_SIZE, len(df))
        batch = [
            build_vector(df.iloc[position], embeddings[position], position)
            for position in range(start, end)
        ]
        index.upsert(vectors=batch)

    stats = index.describe_index_stats()
    print(f"Uploaded vectors: {len(df)}")
    print(f"Index vector count: {stats.total_vector_count}")


if __name__ == "__main__":
    main()
