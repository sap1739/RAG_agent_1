from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable


STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "have",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "with",
    "will",
    "shall",
    "should",
}


TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_'-]*|\d+(?:\.\d+)?")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


@dataclass(frozen=True)
class Chunk:
    id: str
    document_id: str
    source: str
    text: str
    start_word: int
    end_word: int


def normalize_space(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def tokenize(value: str, *, keep_stopwords: bool = False) -> list[str]:
    tokens = [token.lower().strip("'_-") for token in TOKEN_RE.findall(value)]
    tokens = [token for token in tokens if token]
    if keep_stopwords:
        return tokens
    return [token for token in tokens if token not in STOPWORDS and len(token) > 1]


def split_sentences(value: str) -> list[str]:
    value = re.sub(r"\s+(?=(?:REQ|AC|FR|NFR|BR|US)[-_][A-Z0-9-]+:)", "\n", value)
    value = re.sub(r"\s+(?=##?\s+)", "\n", value)
    if not value.strip():
        return []
    parts: list[str] = []
    for block in re.split(r"\n+", value):
        cleaned = normalize_space(block)
        if cleaned:
            parts.extend(SENTENCE_RE.split(cleaned))
    return [part.strip() for part in parts if part.strip()]


def chunk_text(
    document_id: str,
    source: str,
    text: str,
    *,
    chunk_words: int = 180,
    overlap_words: int = 45,
) -> list[Chunk]:
    words = normalize_space(text).split()
    if not words:
        return []

    chunks: list[Chunk] = []
    start = 0
    index = 0
    while start < len(words):
        end = min(start + chunk_words, len(words))
        body = " ".join(words[start:end])
        digest = hashlib.sha1(f"{document_id}:{start}:{end}:{body}".encode()).hexdigest()[:16]
        chunks.append(
            Chunk(
                id=f"chunk_{digest}",
                document_id=document_id,
                source=source,
                text=body,
                start_word=start,
                end_word=end,
            )
        )
        index += 1
        if end == len(words):
            break
        start = max(index * (chunk_words - overlap_words), start + 1)
    return chunks


def term_frequency(tokens: Iterable[str]) -> Counter[str]:
    return Counter(tokens)


def hashed_vector(tokens: Iterable[str], *, dimensions: int = 384) -> dict[int, float]:
    counts = Counter(tokens)
    vector: dict[int, float] = {}
    for token, count in counts.items():
        digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
        bucket = int.from_bytes(digest, "big") % dimensions
        sign = 1.0 if digest[0] % 2 == 0 else -1.0
        vector[bucket] = vector.get(bucket, 0.0) + sign * (1.0 + math.log(count))
    norm = math.sqrt(sum(value * value for value in vector.values())) or 1.0
    return {key: value / norm for key, value in vector.items()}


def cosine(left: dict[int, float], right: dict[int, float]) -> float:
    if len(left) > len(right):
        left, right = right, left
    return sum(value * right.get(key, 0.0) for key, value in left.items())


def stable_id(value: str, prefix: str) -> str:
    return f"{prefix}_{hashlib.sha1(value.encode()).hexdigest()[:16]}"
