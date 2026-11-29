"""Entorno de pruebas: bóveda de juguete, índice temporal y sin red.

Las variables se fijan ANTES de importar `config`, que las lee al importarse
(y `load_dotenv` no pisa las que ya existen, así que la clave real de .env no se usa).
"""
import os
import tempfile
from pathlib import Path

import pytest

_TMP = Path(tempfile.mkdtemp(prefix="rag-notes-tests-"))
VAULT = _TMP / "vault"
os.environ.update(
    ANTHROPIC_API_KEY="sk-test",
    VAULT_PATH=str(VAULT),
    VAULT_NAME="Test-Vault",
    CHROMA_PATH=str(_TMP / "db"),
    MIN_SCORE="0.0",
)

VAULT.mkdir(parents=True, exist_ok=True)
(VAULT / "docker.md").write_text(
    "---\ntags: [devops]\n---\n# Docker - Chuleta\n\n## Limpieza\n\n"
    "Para limpiar imágenes uso `docker system prune -a`.\n",
    encoding="utf-8",
)
(VAULT / "git.md").write_text("Uso ramas main, develop y feature.\n", encoding="utf-8")
(VAULT / "retro.md").write_text(
    "# Retro\n\nDecidimos usar merge commits en develop.\n", encoding="utf-8"
)

from tests.fakes import FakeClient  # noqa: E402


@pytest.fixture(scope="session")
def indexed_vault() -> Path:
    from rag.index import sync

    sync(VAULT)
    return VAULT


@pytest.fixture
def chat(indexed_vault):
    from rag.engine import NotesChat

    c = NotesChat()
    c.client = FakeClient()
    return c
