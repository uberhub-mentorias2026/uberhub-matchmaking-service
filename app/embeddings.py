"""Provedores de embedding (CR-01).

Produção usa um modelo multilíngue real (intfloat/multilingual-e5-small, 384 dim).
O provedor por hashing de n-gramas fica apenas como dublê de teste: é determinístico,
não baixa nada, mas NÃO é semântico.
"""
from __future__ import annotations

import hashlib
import os
import re
import threading
from functools import lru_cache
from typing import Protocol, runtime_checkable

import numpy as np

EMBEDDING_DIM = 384


@runtime_checkable
class EmbeddingProvider(Protocol):
    model_name: str
    dim: int
    # Cosseno típico entre textos sem relação. Usado para reescalar a similaridade
    # para [0, 1] em termos absolutos (ver scoring.rescale_cosine / CR-07).
    cosine_floor: float

    def embed_query(self, text: str) -> list[float]: ...

    def embed_passage(self, text: str) -> list[float]: ...

    def embed_passages(self, texts: list[str]) -> list[list[float]]: ...


class E5EmbeddingProvider:
    """multilingual-e5: exige os prefixos 'query: ' e 'passage: '."""

    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-small",
        device: str | None = None,
        cosine_floor: float = 0.70,
    ) -> None:
        self.model_name = model_name
        self.dim = EMBEDDING_DIM
        self.cosine_floor = cosine_floor
        self._device = device
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    # Import tardio: os testes com o dublê não precisam de torch.
                    from sentence_transformers import SentenceTransformer

                    model = SentenceTransformer(self.model_name, device=self._device)
                    # sentence-transformers 5.x renomeou o método; aceita as duas versões.
                    get_dim = getattr(model, "get_embedding_dimension", None) or (
                        model.get_sentence_embedding_dimension
                    )
                    dim = get_dim()
                    if dim != self.dim:
                        raise RuntimeError(
                            f"Modelo {self.model_name} tem {dim} dimensões; "
                            f"a coluna embedding é vector({self.dim})."
                        )
                    self._model = model
        return self._model

    def _encode(self, text: str) -> list[float]:
        vec = self._load().encode(text, normalize_embeddings=True)
        return np.asarray(vec, dtype=np.float32).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self._encode(f"query: {text}")

    def embed_passage(self, text: str) -> list[float]:
        return self._encode(f"passage: {text}")

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        """Lote: os mentores sem vetor em cache são codificados numa só chamada."""
        if not texts:
            return []
        vecs = self._load().encode(
            [f"passage: {t}" for t in texts], normalize_embeddings=True, batch_size=32
        )
        return np.asarray(vecs, dtype=np.float32).tolist()


class HashingEmbeddingProvider:
    """Dublê de teste: hashing de n-gramas de caracteres (o antigo generate_embedding)."""

    def __init__(self, dim: int = EMBEDDING_DIM) -> None:
        self.model_name = "test-hashing-ngrams"
        self.dim = dim
        self.cosine_floor = 0.0

    @staticmethod
    def _features(text: str) -> list[str]:
        clean = re.sub(r"[^a-z0-9áàâãéèêíïóôõöúçñ\s-]", " ", text.lower())
        tokens = [t for t in clean.split() if len(t) >= 2]
        features = list(tokens)
        for token in tokens:
            padded = f"<{token}>"
            for n in (3, 4, 5):
                if len(padded) >= n:
                    features.extend(padded[i : i + n] for i in range(len(padded) - n + 1))
        return features

    def _encode(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        for feat in self._features(text):
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            h = int.from_bytes(digest, "little")
            vec[h % self.dim] += 1.0 if (h >> 63) == 0 else -1.0
        norm = np.linalg.norm(vec)
        return (vec / norm).tolist() if norm > 0 else vec.tolist()

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)

    def embed_passage(self, text: str) -> list[float]:
        return self._encode(text)

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]


@lru_cache(maxsize=1)
def get_embedding_provider() -> EmbeddingProvider:
    """Escolhe o provedor por EMBEDDING_PROVIDER (e5 | hashing). Padrão: e5."""
    kind = os.getenv("EMBEDDING_PROVIDER", "e5").lower()
    if kind == "hashing":
        return HashingEmbeddingProvider()
    if kind == "e5":
        floor_env = os.getenv("EMBEDDING_COSINE_FLOOR")
        return E5EmbeddingProvider(
            model_name=os.getenv("EMBEDDING_MODEL_NAME", "intfloat/multilingual-e5-small"),
            device=os.getenv("EMBEDDING_DEVICE") or None,
            cosine_floor=float(floor_env) if floor_env else 0.70,
        )
    raise ValueError(f"EMBEDDING_PROVIDER desconhecido: {kind!r}")


def mentor_passage_text(mini_bio: str, areas: list[str]) -> str:
    """Texto do mentor que vira vetor (miniBio + areas). Mudou o texto, muda o hash."""
    return f"{(mini_bio or '').strip()} {' '.join(a.strip() for a in areas)}".strip()


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cosine(a: list[float], b: list[float]) -> float:
    va, vb = np.asarray(a), np.asarray(b)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb)) or 1.0
    return float(va @ vb) / denom
