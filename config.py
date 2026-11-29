"""Configuración central. Todo se puede sobrescribir desde .env."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Carpeta que se indexa: tu bóveda de Obsidian, una carpeta de PDFs, etc.
VAULT_PATH = Path(os.getenv("VAULT_PATH", "./vault")).expanduser().resolve()
VAULT_NAME = os.getenv("VAULT_NAME", VAULT_PATH.name)  # para los links obsidian://

# Dónde vive la base vectorial (persistente en disco)
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
COLLECTION = os.getenv("CHROMA_COLLECTION", "notes")

# Embeddings locales y gratis (multilingüe: sirve para notas en español e inglés)
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

# LLM
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-haiku-5-5")
# Cuánto razona Claude: low | medium | high | xhigh | max (más = mejor y más caro)
CONDENSE_EFFORT = os.getenv("CONDENSE_EFFORT", "low")    # reescribir preguntas de seguimiento
ANSWER_EFFORT = os.getenv("ANSWER_EFFORT", "medium")     # responder con las notas

# Recuperación
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "512"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "64"))
TOP_K = int(os.getenv("TOP_K", "6"))
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.30"))  # descarta fragmentos poco relevantes
MAX_PER_NOTE = int(os.getenv("MAX_PER_NOTE", "3"))  # deja sitio a otras notas en el TOP_K

SUPPORTED_EXTS = {".md", ".txt", ".pdf"}
IGNORED_DIRS = {".obsidian", ".trash", ".git", "node_modules"}
