from __future__ import annotations

import json
import math
import shutil
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from .parsers import discover_files, parse_file
from .text import Chunk, chunk_text, cosine, hashed_vector, stable_id, term_frequency, tokenize


DEFAULT_STORE = Path(".localrag")


@dataclass
class Document:
    id: str
    source: str
    title: str
    characters: int


@dataclass
class SearchResult:
    chunk: Chunk
    score: float
    bm25_score: float
    vector_score: float


class KnowledgeBase:
    def __init__(self, store_dir: Path = DEFAULT_STORE) -> None:
        self.store_dir = store_dir
        self.index_path = store_dir / "index.json"
        self.documents: dict[str, Document] = {}
        self.chunks: dict[str, Chunk] = {}
        self.chunk_terms: dict[str, Counter[str]] = {}
        self.chunk_vectors: dict[str, dict[int, float]] = {}
        self.document_frequency: Counter[str] = Counter()
        self.average_chunk_length = 1.0
        self._loaded = False

    def load(self) -> "KnowledgeBase":
        if not self.index_path.exists():
            self._loaded = True
            return self
        data = json.loads(self.index_path.read_text(encoding="utf-8"))
        self.documents = {
            item["id"]: Document(**item) for item in data.get("documents", [])
        }
        self.chunks = {
            item["id"]: Chunk(**item) for item in data.get("chunks", [])
        }
        self.chunk_terms = {
            chunk_id: Counter(tokens) for chunk_id, tokens in data.get("chunk_terms", {}).items()
        }
        self.chunk_vectors = {
            chunk_id: {int(key): value for key, value in vector.items()}
            for chunk_id, vector in data.get("chunk_vectors", {}).items()
        }
        self.document_frequency = Counter(data.get("document_frequency", {}))
        self.average_chunk_length = float(data.get("average_chunk_length", 1.0))
        self._loaded = True
        return self

    def save(self) -> None:
        self.store_dir.mkdir(parents=True, exist_ok=True)
        data = {
            "documents": [asdict(document) for document in self.documents.values()],
            "chunks": [asdict(chunk) for chunk in self.chunks.values()],
            "chunk_terms": {key: dict(value) for key, value in self.chunk_terms.items()},
            "chunk_vectors": {
                key: {str(bucket): weight for bucket, weight in value.items()}
                for key, value in self.chunk_vectors.items()
            },
            "document_frequency": dict(self.document_frequency),
            "average_chunk_length": self.average_chunk_length,
        }
        self.index_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def reset(self) -> None:
        if self.store_dir.exists():
            shutil.rmtree(self.store_dir)
        self.documents.clear()
        self.chunks.clear()
        self.chunk_terms.clear()
        self.chunk_vectors.clear()
        self.document_frequency.clear()
        self.average_chunk_length = 1.0
        self._loaded = True

    def ingest_paths(self, paths: Iterable[Path]) -> list[Document]:
        self._ensure_loaded()
        files = discover_files([Path(path) for path in paths])
        ingested: list[Document] = []
        for file_path in files:
            text = parse_file(file_path)
            if not text.strip():
                continue
            document_id = stable_id(str(file_path.resolve()) + text[:500], "doc")
            document = Document(
                id=document_id,
                source=str(file_path.resolve()),
                title=file_path.name,
                characters=len(text),
            )
            self._remove_document(document_id)
            self.documents[document_id] = document
            for chunk in chunk_text(document_id, document.source, text):
                self.chunks[chunk.id] = chunk
                tokens = tokenize(chunk.text)
                self.chunk_terms[chunk.id] = term_frequency(tokens)
                self.chunk_vectors[chunk.id] = hashed_vector(tokens)
            ingested.append(document)
        self._recompute_statistics()
        self.save()
        return ingested

    def search(self, query: str, *, limit: int = 6) -> list[SearchResult]:
        self._ensure_loaded()
        query_tokens = tokenize(query)
        if not query_tokens or not self.chunks:
            return []
        query_terms = term_frequency(query_tokens)
        query_vector = hashed_vector(query_tokens)
        results: list[SearchResult] = []
        for chunk_id, chunk in self.chunks.items():
            bm25 = self._bm25(query_terms, self.chunk_terms.get(chunk_id, Counter()))
            vector = cosine(query_vector, self.chunk_vectors.get(chunk_id, {}))
            score = (0.68 * bm25) + (0.32 * vector)
            if score > 0:
                results.append(SearchResult(chunk=chunk, score=score, bm25_score=bm25, vector_score=vector))
        results.sort(key=lambda item: item.score, reverse=True)
        return results[:limit]

    def stats(self) -> dict[str, int | float]:
        self._ensure_loaded()
        return {
            "documents": len(self.documents),
            "chunks": len(self.chunks),
            "terms": len(self.document_frequency),
            "average_chunk_length": round(self.average_chunk_length, 2),
        }

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()

    def _remove_document(self, document_id: str) -> None:
        stale_chunks = [chunk_id for chunk_id, chunk in self.chunks.items() if chunk.document_id == document_id]
        for chunk_id in stale_chunks:
            self.chunks.pop(chunk_id, None)
            self.chunk_terms.pop(chunk_id, None)
            self.chunk_vectors.pop(chunk_id, None)
        self.documents.pop(document_id, None)

    def _recompute_statistics(self) -> None:
        frequency: Counter[str] = Counter()
        total_length = 0
        for terms in self.chunk_terms.values():
            frequency.update(terms.keys())
            total_length += sum(terms.values())
        self.document_frequency = frequency
        self.average_chunk_length = total_length / max(len(self.chunk_terms), 1)

    def _bm25(self, query_terms: Counter[str], chunk_terms: Counter[str]) -> float:
        chunk_length = sum(chunk_terms.values()) or 1
        total_chunks = max(len(self.chunk_terms), 1)
        k1 = 1.5
        b = 0.75
        score = 0.0
        for term, query_count in query_terms.items():
            term_count = chunk_terms.get(term, 0)
            if term_count == 0:
                continue
            df = self.document_frequency.get(term, 0)
            idf = math.log(1 + (total_chunks - df + 0.5) / (df + 0.5))
            numerator = term_count * (k1 + 1)
            denominator = term_count + k1 * (1 - b + b * chunk_length / self.average_chunk_length)
            score += query_count * idf * numerator / denominator
        return score

