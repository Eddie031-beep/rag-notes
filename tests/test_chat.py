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


def test_completer_only_for_commands(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # Sin consola real (pytest): sesión de prompt_toolkit con entrada/salida falsas
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        completer = cli.make_session().completer

    def words(text):
        return [c.text for c in completer.get_completions(Document(text), None)]

    assert "/fuentes" in words("/fu")
    assert words("hola") == []
