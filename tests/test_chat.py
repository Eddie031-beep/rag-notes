from pathlib import Path
from types import SimpleNamespace

import anthropic
import httpx2
from prompt_toolkit.application import create_app_session
from prompt_toolkit.document import Document
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console

import chat as cli


def _console():
    return Console(record=True, width=80)


def _fake_chat(stream=None):
    fake = SimpleNamespace(resets=0)
    fake.reset = lambda: setattr(fake, "resets", fake.resets + 1)
    fake.ask_stream = stream or (lambda q: iter([]))
    return fake


def test_limpiar_resets_and_alias():
    fake = _fake_chat()
    assert cli.handle_command("/limpiar", fake, None, _console()) is True
    assert cli.handle_command("/reset", fake, None, _console()) is True
    assert fake.resets == 2


def test_unknown_command_shows_help():
    c = _console()
    cli.handle_command("/foo", _fake_chat(), None, c)
    out = c.export_text()
    assert "Comando desconocido: /foo" in out and "/ayuda" in out


def test_fuentes_before_answer():
    c = _console()
    cli.handle_command("/fuentes", _fake_chat(), None, c)
    assert "haz una pregunta primero" in c.export_text()


def test_salir():
    assert cli.handle_command("/salir", _fake_chat(), None, _console()) is False


def test_run_question_api_error_panel():
    def boom(q):
        raise anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.anthropic.com"))
        yield  # generador

    c = _console()
    assert cli.run_question("hola", _fake_chat(boom), c) is None
    assert "No se pudo conectar con la API" in c.export_text()


def test_completer_only_for_commands(tmp_path):
    # Sin consola real (pytest): sesión de prompt_toolkit con entrada/salida falsas
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        completer = cli.make_session(tmp_path / ".chat_history").completer

    def words(text):
        return [c.text for c in completer.get_completions(Document(text), None)]

    assert "/fuentes" in words("/fu")
    assert words("hola") == []


def test_mid_stream_network_drop_shows_panel():
    from rag.engine import Status, TextDelta

    def drop(q):
        yield Status("pensando")
        yield TextDelta("Hola")
        raise httpx2.RemoteProtocolError("peer closed connection")

    c = _console()
    assert cli.run_question("hola", _fake_chat(drop), c) is None
    assert "No se pudo conectar con la API" in c.export_text()


def test_markup_in_command_does_not_crash():
    c = _console()
    assert cli.handle_command("/[/x]", _fake_chat(), None, c) is True
    assert "Comando desconocido: /[/x]" in c.export_text()


def test_unique_prefix_runs_command():
    c = _console()
    cli.handle_command("/fuent", _fake_chat(), None, c)
    out = c.export_text()
    assert "Comando desconocido" not in out and "haz una pregunta primero" in out


def test_slash_alone_shows_help_without_reset():
    fake, c = _fake_chat(), _console()
    cli.handle_command("/", fake, None, c)
    out = c.export_text()
    assert fake.resets == 0 and "Comandos:" in out and "Comando desconocido" not in out


def _answer_with_source():
    from llama_index.core.schema import NodeWithScore, TextNode
    from rag.engine import Answer
    src = [NodeWithScore(node=TextNode(text="t", metadata={"source": "a.md"}), score=.5)]
    return Answer("Sí [1].", src)


def test_ctrl_c_while_drawing_sources_keeps_answer(monkeypatch):
    from rag.engine import Done

    ans = _answer_with_source()

    def interrupted(*a, **kw):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "render_sources", interrupted)
    assert cli.run_question("hola", _fake_chat(lambda q: iter([Done(ans)])), _console()) is ans


def test_ctrl_c_during_command_does_not_exit(monkeypatch):
    def interrupted(*a, **kw):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "render_notes", interrupted)
    c, last = _console(), _answer_with_source()
    assert cli.dispatch("/notas", _fake_chat(), last, c) == (True, last)
    assert "(interrumpido)" in c.export_text()


def test_dispatch_keeps_last_answer_when_question_fails():
    def boom(q):
        raise anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.anthropic.com"))
        yield

    last = _answer_with_source()
    assert cli.dispatch("hola", _fake_chat(boom), last, _console()) == (True, last)


def test_history_file_is_in_project_folder():
    assert cli.HISTORY_FILE.is_absolute()
    assert cli.HISTORY_FILE.parent == Path(cli.__file__).resolve().parent


def test_limpiar_also_clears_scrollback():
    import io
    buf = io.StringIO()
    c = Console(file=buf, force_terminal=True, width=80)
    cli.handle_command("/limpiar", _fake_chat(), None, c)
    assert "\x1b[3J" in buf.getvalue()
