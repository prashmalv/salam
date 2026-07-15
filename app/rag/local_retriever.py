"""Dependency-free TF-IDF retriever for the offline demo.

No numpy, no scikit-learn, no cloud — pure Python. Good enough to make the demo
WebUI return grounded, cited answers over the curated MSME knowledge base.
Handles English and Hindi (Devanagari) via simple unicode-aware tokenisation.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from functools import lru_cache
from typing import Any, Dict, List, Tuple

# Matches Latin words/numbers and Devanagari words.
_TOKEN_RE = re.compile(r"[a-z0-9]+|[ऀ-ॿ]+", re.UNICODE)

_STOP = {
    # English
    "the", "a", "an", "is", "are", "of", "to", "for", "and", "or", "in", "on",
    "what", "how", "do", "i", "my", "can", "does", "with", "at", "by", "be",
    "which", "you", "your", "me", "it", "this", "that", "as", "from", "was",
    # Hindi (common)
    "है", "हैं", "का", "की", "के", "को", "में", "और", "क्या", "कैसे", "कौन",
    "कौन-से", "मेरा", "मेरे", "मेरी", "से", "पर", "एक", "यह", "वह", "हेतु",
    "करें", "कर", "लिए",
}


def _tokenize(text: str) -> List[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOP and len(t) > 1]


class TfidfIndex:
    # Title/keyword hits are far more discriminative than body words in a small,
    # curated KB (e.g. the acronym "CGTMSE"), so weight them heavily.
    TITLE_WEIGHT = 5
    KEYWORD_WEIGHT = 6

    def __init__(self, docs: List[Dict[str, Any]]):
        self.docs = docs
        self._doc_tokens: List[Counter] = []
        df: Counter = Counter()
        for d in docs:
            body = _tokenize(d.get("content", ""))
            title = _tokenize(d.get("title", "")) * self.TITLE_WEIGHT
            kw_text = " ".join(d.get("keywords", []))
            keywords = _tokenize(kw_text) * self.KEYWORD_WEIGHT
            toks = body + title + keywords
            tf = Counter(toks)
            self._doc_tokens.append(tf)
            for term in tf:
                df[term] += 1
        n = max(1, len(docs))
        self._idf = {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}
        self._doc_vectors = [self._to_vec(tf) for tf in self._doc_tokens]
        self._doc_norms = [math.sqrt(sum(v * v for v in vec.values())) or 1.0
                           for vec in self._doc_vectors]

    def _to_vec(self, tf: Counter) -> Dict[str, float]:
        total = sum(tf.values()) or 1
        return {t: (c / total) * self._idf.get(t, 0.0) for t, c in tf.items()}

    def search(self, query: str, top_k: int = 4) -> List[Tuple[Dict[str, Any], float]]:
        q_tf = Counter(_tokenize(query))
        if not q_tf:
            return []
        q_vec = self._to_vec(q_tf)
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0
        scored: List[Tuple[Dict[str, Any], float]] = []
        for doc, dvec, dnorm in zip(self.docs, self._doc_vectors, self._doc_norms):
            dot = sum(q_vec[t] * dvec.get(t, 0.0) for t in q_vec)
            sim = dot / (q_norm * dnorm)
            if sim > 0:
                scored.append((doc, sim))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]


@lru_cache
def load_index(path: str) -> TfidfIndex:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return TfidfIndex(data.get("documents", []))
