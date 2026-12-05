"""Load the 40 source documents (DOCX or TXT) into structured Document objects.

Each document keeps its ID, filename, category, title and its sections (Heading 1 blocks),
so every later module (search, explorer, RAG) can attribute text to a real source.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import config

SKIP_PARAGRAPH = re.compile(r"^(student:|course:|date:|a source-based educational report|prepared using)", re.I)
REFERENCE_HEADING = re.compile(r"^(references|further reading|sources|bibliography|contents and learning objectives|review questions)", re.I)


@dataclass
class Section:
    heading: str
    text: str


@dataclass
class Document:
    doc_id: str
    filename: str
    category: str
    title: str
    sections: list[Section] = field(default_factory=list)

    @property
    def text(self) -> str:
        parts = [self.title] + [f"{s.heading}. {s.text}" for s in self.sections]
        return "\n".join(parts)

    @property
    def content_hash(self) -> str:
        return hashlib.md5(self.text.encode("utf-8")).hexdigest()


def _docx_blocks(path: Path):
    """Yield (style_name, text) for paragraphs and table rows in document order."""
    from docx import Document as DocxDocument
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    d = DocxDocument(str(path))
    for child in d.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            p = Paragraph(child, d)
            yield p.style.name, p.text.strip()
        elif tag == "tbl":
            t = Table(child, d)
            for row in t.rows:
                cells = []
                for c in row.cells:
                    if c.text.strip() and c.text.strip() not in cells:
                        cells.append(c.text.strip())
                if cells:
                    yield "TableRow", " - ".join(cells)


def _txt_blocks(path: Path):
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if line:
            yield "Normal", line


def _parse_file(path: Path, doc_id: str, category: str) -> Document:
    blocks = _docx_blocks(path) if path.suffix.lower() == ".docx" else _txt_blocks(path)
    title = re.sub(r"^\d+\s*", "", path.stem.replace("_", " "))
    sections: list[Section] = []
    cur_head, cur_text, in_refs = "Overview", [], False

    def flush():
        if cur_text and not in_refs:
            sections.append(Section(cur_head, " ".join(cur_text).strip()))

    for style, text in blocks:
        if not text:
            continue
        if style == "Title":
            title = text
            continue
        if style.startswith("Heading"):
            flush()
            cur_head, cur_text = re.sub(r"^\d+\.\s*", "", text), []
            in_refs = bool(REFERENCE_HEADING.match(cur_head))
            continue
        if style == "Subtitle" or SKIP_PARAGRAPH.match(text) or text.isupper() and len(text) < 40:
            continue
        cur_text.append(text)
    flush()
    return Document(doc_id, path.name, category, title, sections)


def load_documents(root: Path | None = None) -> list[Document]:
    """Load all documents under root (sub-folder per category). Raises a clear error if missing."""
    root = Path(root or config.DOCUMENTS_DIR)
    if not root.exists():
        raise FileNotFoundError(
            f"Documents folder not found: {root}\n"
            "Copy your 40 documents into data/documents/<Category>/ or set DOCUMENTS_DIR in .env."
        )
    docs: list[Document] = []
    for folder, (code, display, _icon) in config.CATEGORIES.items():
        sub = root / folder
        if not sub.exists():  # tolerate different capitalisation
            matches = [p for p in root.iterdir() if p.is_dir() and p.name.lower() == folder.lower()]
            if not matches:
                continue
            sub = matches[0]
        files = sorted(p for p in sub.iterdir() if p.suffix.lower() in (".docx", ".txt") and not p.name.startswith("~"))
        for i, f in enumerate(files, 1):
            doc = _parse_file(f, f"{code}-{i:02d}", display)
            if doc.sections:
                docs.append(doc)
    if not docs:
        raise FileNotFoundError(f"No readable .docx/.txt documents found under {root}")
    return docs


def make_passages(doc: Document, max_words: int = 110) -> list[dict]:
    """Split each section into passages of about max_words, keeping provenance."""
    out = []
    n = 0
    for sec in doc.sections:
        sentences = re.split(r"(?<=[.!?])\s+", sec.text)
        buf: list[str] = []
        count = 0
        for s in sentences + [None]:
            if s is None or (count + len(s.split()) > max_words and buf):
                if buf:
                    n += 1
                    out.append({
                        "id": f"{doc.doc_id}::p{n:02d}",
                        "doc_id": doc.doc_id,
                        "filename": doc.filename,
                        "title": doc.title,
                        "category": doc.category,
                        "section": sec.heading,
                        "text": " ".join(buf),
                    })
                buf, count = [], 0
            if s:
                buf.append(s)
                count += len(s.split())
    return out
