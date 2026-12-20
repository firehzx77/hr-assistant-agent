"""条款级切分：把结构化 Markdown 政策文件切成 PolicyChunk。

约定格式（缺一不可，格式不符直接报错，不做猜测性解析）：
    # 文档标题
    > 文档编号：DOC-ID ...
    ## 第一章 章节标题
    ### 第一条 条款标题
    条款正文……
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_DOC_ID_RE = re.compile(r"文档编号[：:]\s*([A-Za-z0-9\-_]+)")
_CHAPTER_RE = re.compile(r"^##\s+(?P<no>第[一二三四五六七八九十百零〇]+章)\s*(?P<title>.*)$")
_ARTICLE_RE = re.compile(r"^###\s+(?P<no>第[一二三四五六七八九十百零〇]+条)\s*(?P<title>.*)$")


@dataclass(frozen=True)
class PolicyChunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    chapter_no: str
    chapter_title: str
    article_no: str
    article_title: str
    text: str
    source_path: str

    @property
    def citation_label(self) -> str:
        return f"《{self.doc_title}》{self.chapter_no} {self.article_no} {self.article_title}"


def load_policy(path: str | Path) -> list[PolicyChunk]:
    """读取 Markdown 政策文件并按「章 / 条」切成条款级 chunk。"""
    path = Path(path)
    raw = path.read_text(encoding="utf-8")
    lines = raw.splitlines()

    doc_title: str | None = None
    doc_id: str | None = None
    chapter: tuple[str, str] | None = None
    article: tuple[str, str] | None = None
    body: list[str] = []
    chunks: list[PolicyChunk] = []
    seen_ids: set[str] = set()

    def flush() -> None:
        nonlocal article, body
        if article is None:
            return
        if chapter is None:
            raise ValueError(f"条款 {article[0]} 出现在任何章之前：{path}")
        text = "\n".join(body).strip()
        if not text:
            raise ValueError(f"条款 {article[0]} 没有正文：{path}")
        chunk_id = f"{doc_id}::{article[0]}"
        if chunk_id in seen_ids:
            raise ValueError(f"条款编号重复：{chunk_id}")
        seen_ids.add(chunk_id)
        chunks.append(
            PolicyChunk(
                chunk_id=chunk_id,
                doc_id=doc_id or path.stem,
                doc_title=doc_title or path.stem,
                chapter_no=chapter[0],
                chapter_title=chapter[1],
                article_no=article[0],
                article_title=article[1],
                text=text,
                source_path=str(path),
            )
        )
        article = None
        body = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("# ") and doc_title is None and not stripped.startswith("##"):
            doc_title = stripped[2:].strip()
            continue
        if doc_id is None:
            m = _DOC_ID_RE.search(stripped)
            if m:
                doc_id = m.group(1)
                continue
        m_ch = _CHAPTER_RE.match(stripped)
        if m_ch:
            flush()
            chapter = (m_ch.group("no"), m_ch.group("title").strip())
            continue
        m_art = _ARTICLE_RE.match(stripped)
        if m_art:
            flush()
            article = (m_art.group("no"), m_art.group("title").strip())
            continue
        if article is not None and stripped:
            body.append(stripped)

    flush()

    if not doc_title:
        raise ValueError(f"缺少 `# 文档标题`：{path}")
    if not doc_id:
        raise ValueError(f"缺少 `文档编号：` 元信息：{path}")
    if not chunks:
        raise ValueError(f"未解析到任何条款：{path}")
    return chunks
