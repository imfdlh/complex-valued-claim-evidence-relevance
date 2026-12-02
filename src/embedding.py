from functools import lru_cache
from typing import Sequence

import numpy as np


@lru_cache(maxsize=2)
def load_embedding_model(model_name: str):
    """Load a Sentence Transformers-compatible model hosted on Hugging Face."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def get_embedding(text: str, model_name: str) -> np.ndarray:
    model = load_embedding_model(model_name)
    vector = model.encode(
        text,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(vector, dtype=np.float32)


def get_embeddings(
    texts: Sequence[str],
    model_name: str,
    batch_size: int = 32,
) -> np.ndarray:
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    model = load_embedding_model(model_name)
    vectors = model.encode(
        list(texts),
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)
