"""Lee la bóveda y convierte cada archivo en un Document de LlamaIndex.

Para notas de Obsidian: separa el frontmatter YAML (tags, aliases) como metadata
y limpia la sintaxis [[wikilink|alias]] para que el texto quede legible.
"""
import hashlib
import re
from pathlib import Path
from typing import Iterator

from llama_index.core import Document

import config

FRONTMATTER = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)
WIKILINK = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|([^\]]+))?\]\]")
INLINE_TAG = re.compile(r"(?<!\S)#([\w/-]+)")
H1 = re.compile(r"#\s")


def iter_files(root: Path) -> Iterator[Path]:
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in config.SUPPORTED_EXTS:
            if not any(part in config.IGNORED_DIRS for part in path.parts):
                yield path


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _parse_markdown(raw: str) -> tuple[str, list[str], list[str]]:
    """Devuelve (texto limpio, tags, links salientes)."""
    tags: list[str] = []
    m = FRONTMATTER.match(raw)
    if m:
        fm = m.group(1)
        tags += re.findall(r"^\s*-\s*([\w/-]+)\s*$", fm, re.MULTILINE)  # tags en lista
        inline = re.search(r"^tags:\s*\[(.*?)\]", fm, re.MULTILINE)       # tags: [a, b]
        if inline:
            tags += [t.strip() for t in inline.group(1).split(",") if t.strip()]
        raw = raw[m.end():]

    links = [l.strip() for l, _ in WIKILINK.findall(raw)]
    text = WIKILINK.sub(lambda x: x.group(2) or x.group(1), raw)
    tags += INLINE_TAG.findall(text)
    return text.strip(), sorted(set(tags)), sorted(set(links))


def _read_pdf(path: Path) -> list[tuple[str, int]]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return [(page.extract_text() or "", i + 1) for i, page in enumerate(reader.pages)]


def load_file(path: Path, root: Path) -> list[Document]:
    rel = path.relative_to(root).as_posix()
    base = {"source": rel, "title": path.stem, "file_hash": file_hash(path)}

    if path.suffix.lower() == ".pdf":
        return [
            Document(text=text, metadata={**base, "page": page})
            for text, page in _read_pdf(path)
            if text.strip()
        ]

    raw = path.read_text(encoding="utf-8", errors="ignore")
    if path.suffix.lower() == ".md":
        text, tags, links = _parse_markdown(raw)
        # Chroma solo acepta metadata escalar -> listas como string
        base |= {"tags": ", ".join(tags), "links": ", ".join(links)}
    else:
        text = raw
    text = text.strip()
    if not text:
        return []
    # El título va dentro del texto: mejora mucho la recuperación en notas cortas.
    # Si la nota ya empieza con su propio "# Título" no se duplica.
    if not H1.match(text):
        text = f"# {path.stem}\n\n{text}"
    return [Document(text=text, metadata=base)]
