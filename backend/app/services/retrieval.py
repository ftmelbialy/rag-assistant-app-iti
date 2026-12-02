"""Load the persisted vector store and run hybrid (dense + BM25) retrieval.

Mirrors the retrieve() function in notebooks/rag_pipeline.ipynb. All settings
come from config.json, which the notebook writes next to the vector store.
"""
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import chromadb
import numpy as np
from chromadb.config import Settings as ChromaSettings
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2


def stem(word: str) -> str:
    """Very light stemming, so that "trained", "training" and "train" match."""
    for suffix in ("ing", "ed", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4 and not (suffix == "s" and word.endswith("ss")):
            word = word[: -len(suffix)]
            break
    return word[:-1] if word.endswith("e") and len(word) >= 4 else word


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    source: str
    section: str
    similarity: float


@dataclass(frozen=True)
class RetrievalResult:
    chunks: list[Chunk]
    best_similarity: float


class Retriever:
    def __init__(self, store_dir: Path):
        config_file = store_dir / "config.json"
        if not config_file.is_file():
            raise RuntimeError(
                f"No vector store found in {store_dir}. Run notebooks/rag_pipeline.ipynb first."
            )
        self.config: dict = json.loads(config_file.read_text(encoding="utf-8"))

        client = chromadb.PersistentClient(
            path=str(store_dir), settings=ChromaSettings(anonymized_telemetry=False)
        )
        collection = client.get_collection(self.config["collection_name"], embedding_function=None)
        stored = collection.get(include=["documents", "metadatas", "embeddings"])
        if not stored["ids"]:
            raise RuntimeError("The vector store is empty. Re-run the notebook.")

        self._ids = stored["ids"]
        self._documents = stored["documents"]
        self._metadata = stored["metadatas"]
        self._matrix = np.asarray(stored["embeddings"], dtype=np.float32)

        self._stopwords = set(self.config["stopwords"])
        self._term_counts = [Counter(self._tokenize(d)) for d in self._documents]
        self._doc_len = np.array([sum(t.values()) for t in self._term_counts])
        self._doc_freq = Counter(w for t in self._term_counts for w in t)

        self._embedder = ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])
        self._embedder(["warm up"])  # load (and on first run download) the model at startup

    def __len__(self) -> int:
        return len(self._ids)

    def _tokenize(self, text: str) -> list[str]:
        words = re.findall(r"[a-z0-9]+", text.lower())
        return [stem(w) for w in words if w not in self._stopwords]

    def _bm25(self, question: str) -> np.ndarray:
        k1, b, n = self.config["bm25_k1"], self.config["bm25_b"], len(self)
        scores = np.zeros(n)
        for word in set(self._tokenize(question)):
            if word not in self._doc_freq:
                continue
            idf = np.log(1 + (n - self._doc_freq[word] + 0.5) / (self._doc_freq[word] + 0.5))
            tf = np.array([t[word] for t in self._term_counts])
            scores += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * self._doc_len / self._doc_len.mean()))
        return scores

    def retrieve(self, question: str, top_k: int) -> RetrievalResult:
        query = np.asarray(self._embedder([question])[0], dtype=np.float32)
        similarity = self._matrix @ query  # cosine: all vectors are L2-normalised
        candidates = self.config["candidates"]
        dense = np.argsort(-similarity, kind="stable")[:candidates]
        keyword = self._bm25(question)
        lexical = [i for i in np.argsort(-keyword, kind="stable")[:candidates] if keyword[i] > 0]

        fused: Counter = Counter()
        for ranking in (dense, lexical):
            for rank, i in enumerate(ranking, 1):
                fused[int(i)] += 1 / (self.config["rrf_k"] + rank)
        order = sorted(fused, key=lambda i: (-fused[i], -similarity[i]))[:top_k]

        chunks = [
            Chunk(
                id=self._ids[i],
                text=self._documents[i],
                source=self._metadata[i]["source"],
                section=self._metadata[i]["section"],
                similarity=float(similarity[i]),
            )
            for i in order
        ]
        return RetrievalResult(chunks=chunks, best_similarity=float(similarity[dense[0]]))
