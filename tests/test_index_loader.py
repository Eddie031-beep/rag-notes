import chromadb

import config
from rag.index import _has_body, list_notes
from rag.loader import load_file


def test_has_body():
    assert not _has_body("# T\n\n## S\n")
    assert _has_body("# T\n\ntexto")
    assert _has_body("```bash\n# comentario\n```")


def test_loader_keeps_own_h1(tmp_path):
    (tmp_path / "con h1.md").write_text("# Mi título\n\ncuerpo", encoding="utf-8")
    assert load_file(tmp_path / "con h1.md", tmp_path)[0].text == "# Mi título\n\ncuerpo"


def test_loader_adds_title_without_h1(tmp_path):
    (tmp_path / "sin h1.md").write_text("cuerpo sin título", encoding="utf-8")
    assert load_file(tmp_path / "sin h1.md", tmp_path)[0].text == "# sin h1\n\ncuerpo sin título"


def test_no_heading_only_chunks(indexed_vault):
    col = chromadb.PersistentClient(path=config.CHROMA_PATH).get_collection(config.COLLECTION)
    assert all(_has_body(d) for d in col.get(include=["documents"])["documents"])


def test_list_notes(indexed_vault):
    notes = list_notes()
    assert {"docker.md", "git.md", "retro.md"} <= notes.keys()
    assert all(n >= 1 for n in notes.values())
