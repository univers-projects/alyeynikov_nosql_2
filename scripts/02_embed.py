# scripts/02_embed.py
import os
import time
import logging
import warnings

import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


warnings.filterwarnings("ignore", category=FutureWarning, module="huggingface_hub.file_download")
logging.getLogger("sentence_transformers.SentenceTransformer").setLevel(logging.ERROR)

load_dotenv()

INPUT_PARQUET = os.getenv("PREPARED_PARQUET", "data/arxiv_subset.parquet")
OUTPUT_DIR = os.getenv("EMBEDDING_OUTPUT_DIR", "embeddings")
OUTPUT_FILE = os.getenv("EMBEDDING_OUTPUT", os.path.join(OUTPUT_DIR, "embeddings.npy"))
MODEL_NAME = os.getenv("EMBEDDING_MODEL", "allenai/specter2_base")
DEFAULT_DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
DEVICE = os.getenv("EMBEDDING_DEVICE", DEFAULT_DEVICE)
DEFAULT_BATCH_SIZE = "2" if DEVICE == "mps" else "16"
BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", DEFAULT_BATCH_SIZE))
MAX_SEQ_LENGTH = int(os.getenv("EMBEDDING_MAX_SEQ_LENGTH", "256"))
SLEEP_SECONDS = float(os.getenv("EMBEDDING_SLEEP_SECONDS", "0.1"))
TORCH_THREADS = int(os.getenv("TORCH_THREADS", "4"))
LIMIT = os.getenv("EMBEDDING_LIMIT")


def build_texts(df: pd.DataFrame) -> list[str]:
    titles = df["title"].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    abstracts = df["abstract"].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    return (titles + " [SEP] " + abstracts).tolist()


def main() -> None:
    torch.set_num_threads(TORCH_THREADS)

    df = pd.read_parquet(INPUT_PARQUET)
    if LIMIT:
        df = df.head(int(LIMIT))

    texts = build_texts(df)

    model = SentenceTransformer(MODEL_NAME, device=DEVICE)
    model.max_seq_length = MAX_SEQ_LENGTH

    output_dir = os.path.dirname(OUTPUT_FILE)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    embeddings = np.lib.format.open_memmap(
        OUTPUT_FILE,
        mode="w+",
        dtype=np.float32,
        shape=(len(texts), model.get_sentence_embedding_dimension()),
    )

    for start in tqdm(range(0, len(texts), BATCH_SIZE), desc="Encoding batches"):
        end = min(start + BATCH_SIZE, len(texts))
        batch_embeddings = model.encode(
            texts[start:end],
            batch_size=BATCH_SIZE,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        embeddings[start:end] = np.asarray(batch_embeddings, dtype=np.float32)
        embeddings.flush()

        if DEVICE == "mps":
            torch.mps.empty_cache()
        if SLEEP_SECONDS:
            time.sleep(SLEEP_SECONDS)

    first_norm = np.linalg.norm(embeddings[0]) if len(embeddings) else 0.0
    print(f"Processed texts: {len(texts)}")
    print(f"Model: {MODEL_NAME}")
    print(f"Device: {DEVICE}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Max sequence length: {MAX_SEQ_LENGTH}")
    print(f"Torch threads: {TORCH_THREADS}")
    print(f"Sleep between batches: {SLEEP_SECONDS}")
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Embedding dimension: {embeddings.shape[1] if embeddings.ndim == 2 else 0}")
    print(f"First embedding norm: {first_norm:.6f}")
    print(f"Saved embeddings to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
