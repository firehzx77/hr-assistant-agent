"""轻量 BM25 检索器：jieba 分词 + 自实现 BM25Okapi，无外部检索依赖。

检索结果带条款出处（文档、章、条），供模型生成带引用的回答。
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import jieba

from .chunker import PolicyChunk, load_policy

_STOPWORDS = {
    "的", "了", "和", "与", "及", "并", "或", "在", "是", "为", "对", "按", "将", "应", "可",
    "等", "也", "都", "就", "被", "把", "让", "给", "向", "从", "到", "由", "以", "于", "其",
    "之", "而", "且", "但", "如", "若", "则", "即", "有", "吗", "呢", "吧", "啊", "么", "这",
    "那", "哪", "什么", "怎么", "怎样", "如何", "多少", "几天", "几个", "可以", "能否", "是否",
    "我们", "我", "你", "他", "她", "它", "他们", "自己", "公司", "员工", "规定", "制度",
    "一个", "一下", "一些", "需要", "要求", "进行", "以及", "关于", "对于",
}
_CJK_SINGLE = re.compile(r"^[\u4e00-\u9fff]$")
_HAS_WORD_CHAR = re.compile(r"[0-9a-zA-Z\u4e00-\u9fff]")


def tokenize(text: str) -> list[str]:
    """把中文/英文混合文本切成检索词（小写、去停用词、去纯标点与单字虚词）。"""
    tokens: list[str] = []
    for tok in jieba.cut_for_search((text or "").lower()):
        tok = tok.strip()
        if not tok or tok in _STOPWORDS:
            continue
        if not _HAS_WORD_CHAR.search(tok):
            continue
        if _CJK_SINGLE.match(tok):
            continue
        tokens.append(tok)
    return tokens


@dataclass(frozen=True)
class SearchHit:
    chunk: PolicyChunk
    score: float
    matched_terms: tuple[str, ...]

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk.chunk_id,
            "doc_title": self.chunk.doc_title,
            "chapter_no": self.chunk.chapter_no,
            "chapter_title": self.chunk.chapter_title,
            "article_no": self.chunk.article_no,
            "article_title": self.chunk.article_title,
            "citation": self.chunk.citation_label,
            "text": self.chunk.text,
            "score": round(self.score, 4),
            "matched_terms": list(self.matched_terms),
        }


class PolicyRetriever:
    """BM25 索引。标题/章节名加权，正文正常计入。"""

    def __init__(self, chunks: list[PolicyChunk], *, k1: float = 1.5, b: float = 0.75) -> None:
        if not chunks:
            raise ValueError("chunks 不能为空")
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self._tf: list[Counter[str]] = []
        self._dl: list[int] = []
        self._df: Counter[str] = Counter()
        for ch in chunks:
            # 标题、章节名各加权一次，便于「婚假」「旷工」等关键词命中对应条款
            title_text = f"{ch.article_title} {ch.article_title} {ch.chapter_title}"
            tokens = tokenize(title_text) + tokenize(ch.text)
            tf = Counter(tokens)
            self._tf.append(tf)
            self._dl.append(len(tokens))
            self._df.update(tf.keys())
        self._n = len(chunks)
        self._avgdl = sum(self._dl) / self._n if self._n else 0.0

    @classmethod
    def from_markdown(cls, path: str | Path) -> "PolicyRetriever":
        return cls(load_policy(path))

    def _idf(self, term: str) -> float:
        df = self._df.get(term, 0)
        if df == 0:
            return 0.0
        return math.log(1.0 + (self._n - df + 0.5) / (df + 0.5))

    def search(self, query: str, top_k: int = 5, min_score: float = 0.0) -> list[SearchHit]:
        q_tokens = list(dict.fromkeys(tokenize(query)))
        if not q_tokens:
            return []
        scored: list[SearchHit] = []
        for idx, (chunk, tf) in enumerate(zip(self.chunks, self._tf)):
            dl = self._dl[idx]
            score = 0.0
            matched: list[str] = []
            for term in q_tokens:
                f = tf.get(term, 0)
                if f == 0:
                    continue
                idf = self._idf(term)
                if idf <= 0:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * dl / self._avgdl)
                score += idf * f * (self.k1 + 1) / denom
                matched.append(term)
            if score > min_score:
                scored.append(SearchHit(chunk=chunk, score=score, matched_terms=tuple(matched)))
        scored.sort(key=lambda h: (-h.score, h.chunk.chunk_id))
        return scored[:top_k]
