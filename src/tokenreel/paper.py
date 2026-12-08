"""Extractive paper storyboard; no fabricated results or remote services."""
import re
from pathlib import Path

MAX_BYTES = 20 * 1024 * 1024
MAX_CHARS = 200_000
SECTIONS = ("abstract", "introduction", "methods", "methodology", "results",
            "discussion", "conclusion", "conclusions")


def read_paper(path):
    p = Path(path)
    if not p.is_file() or p.stat().st_size > MAX_BYTES:
        raise ValueError("paper missing or exceeds 20 MB")
    ext = p.suffix.lower()
    if ext == ".pdf":
        import pymupdf
        with pymupdf.open(p) as doc:
            if len(doc) > 100:
                raise ValueError("PDF exceeds 100 pages")
            text = "\n".join(page.get_text() for page in doc)
    elif ext == ".docx":
        from docx import Document
        text = "\n".join(p.text for p in Document(path).paragraphs)
    elif ext in {".md", ".txt", ".tex"}:
        text = p.read_text(encoding="utf-8")
    else:
        raise ValueError("supported formats: PDF, DOCX, Markdown, TXT, LaTeX")
    if not text.strip() or len(text) > MAX_CHARS:
        raise ValueError("no extractable text or document exceeds character limit")
    return text


def storyboard(text):
    # Only quote source sentences; section detection is intentionally heuristic.
    text = re.sub(r"\\section\*?\{([^{}]+)\}", r"\n\1\n", text)
    groups = {}
    active = "overview"
    for line in text.splitlines():
        label = re.sub(r"^[#\s\d.IVX]+", "", line).strip().lower()
        if label in SECTIONS:
            active = label
        else:
            groups.setdefault(active, []).append(line)
    out = []
    for label, lines in groups.items():
        content = " ".join(" ".join(lines).split())
        if not content:
            continue
        sentences = re.split(r"(?<=[.!?])\s+", content)
        selected = [s for s in sentences if 0 < len(s) <= 300][:2]
        if selected:
            out.append(f"## {label.title()}\n\n" + "\n\n".join(selected))
    if not out:
        raise ValueError("no short extractable sentences; edit the source first")
    return "\n\n".join(out) + "\n"
