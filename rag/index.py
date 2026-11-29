"""Indexación incremental en ChromaDB.

Cada chunk guarda la ruta del archivo y el hash de su contenido. Al re-ingerir:
  - archivo nuevo          -> se indexa
  - archivo modificado     -> se borran sus chunks viejos y se re-indexa
  - archivo eliminado      -> se borran sus chunks
  - archivo sin cambios    -> se salta (no se recalculan embeddings)
"""
import re
from pathlib import Path

import chromadb
from llama_index.core import Settings, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import MarkdownNodeParser, SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore

import config
from rag.embeddings import FastEmbedEmbedding
from rag.loader import file_hash, iter_files, load_file

HIDDEN_KEYS = ["file_hash", "links"]  # no aportan a la semántica
HEADING_LINE = re.compile(r"^[ \t]*#{1,6}[ \t].*$", re.MULTILINE)


def _has_body(text: str) -> bool:
    """True si el fragmento tiene algo más que líneas de encabezado."""
    return bool(HEADING_LINE.sub("", text).strip())


def setup_embeddings() -> None:
    Settings.embed_model = FastEmbedEmbedding(config.EMBED_MODEL)


def _collection() -> chromadb.Collection:
    client = chromadb.PersistentClient(path=config.CHROMA_PATH)
    return client.get_or_create_collection(config.COLLECTION, metadata={"hnsw:space": "cosine"})


def get_index() -> VectorStoreIndex:
    setup_embeddings()
    store = ChromaVectorStore(chroma_collection=_collection())
    return VectorStoreIndex.from_vector_store(store)


def list_notes() -> dict[str, int]:
    """Notas indexadas y cuántos fragmentos tiene cada una (no usa la API)."""
    counts: dict[str, int] = {}
    for m in _collection().get(include=["metadatas"])["metadatas"]:
        if m and "source" in m:
            counts[m["source"]] = counts.get(m["source"], 0) + 1
    return dict(sorted(counts.items()))


def _indexed_hashes(col: chromadb.Collection) -> dict[str, str]:
    data = col.get(include=["metadatas"])
    return {m["source"]: m.get("file_hash", "") for m in data["metadatas"] if m and "source" in m}


def sync(root: Path = config.VAULT_PATH, rebuild: bool = False) -> dict[str, int]:
    if not root.exists():
        raise SystemExit(f"No existe la carpeta: {root}  (revisa VAULT_PATH en .env)")

    setup_embeddings()
    col = _collection()
    if rebuild:
        chromadb.PersistentClient(path=config.CHROMA_PATH).delete_collection(config.COLLECTION)
        col = _collection()

    indexed = _indexed_hashes(col)
    on_disk = {p.relative_to(root).as_posix(): p for p in iter_files(root)}
    stats = {"nuevos": 0, "actualizados": 0, "eliminados": 0, "sin_cambios": 0, "chunks": 0}

    # 1) Borrar lo que ya no existe en la bóveda
    for source in indexed.keys() - on_disk.keys():
        col.delete(where={"source": source})
        stats["eliminados"] += 1

    # 2) Detectar nuevos / modificados
    docs = []
    for source, path in on_disk.items():
        if source in indexed:
            if indexed[source] == file_hash(path):
                stats["sin_cambios"] += 1
                continue
            col.delete(where={"source": source})
            stats["actualizados"] += 1
        else:
            stats["nuevos"] += 1
        docs += load_file(path, root)

    if not docs:
        return stats

    for d in docs:
        d.excluded_embed_metadata_keys = HIDDEN_KEYS
        d.excluded_llm_metadata_keys = HIDDEN_KEYS

    # 3) Chunking: primero por encabezados Markdown, luego por tamaño
    md_nodes = MarkdownNodeParser().get_nodes_from_documents(docs)
    nodes = SentenceSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    ).get_nodes_from_documents(md_nodes, show_progress=True)
    # Fuera los fragmentos que solo tienen un encabezado: no aportan contenido y
    # ocupan puestos del TOP_K. El encabezado no se pierde: va en header_path.
    nodes = [n for n in nodes if _has_body(n.get_content())]
    stats["chunks"] = len(nodes)
    if not nodes:
        return stats

    # 4) Embeddings + guardado en Chroma
    store = ChromaVectorStore(chroma_collection=col)
    VectorStoreIndex(nodes, storage_context=StorageContext.from_defaults(vector_store=store))
    return stats
