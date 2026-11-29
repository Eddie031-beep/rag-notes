import inspect

from llama_index.core.schema import NodeWithScore, TextNode
from rich.console import Console

from rag import engine
from rag.engine import Answer, Done, Status, TextDelta
from rag import terminal


def _console(**kw):
    return Console(record=True, width=80, force_terminal=True, **kw)


def _sources(n):
    return [NodeWithScore(node=TextNode(text=f"texto {i}", metadata={"source": f"n{i}.md", "title": f"n{i}"}),
                          score=.5) for i in range(1, n + 1)]


def test_render_streams_and_returns_answer():
    ans = Answer("Usa prune [1].", _sources(1))
    events = iter([Status("buscando"), Status("pensando"), TextDelta("Usa "), TextDelta("prune [1]."), Done(ans)])
    c = _console()
    assert terminal.render_answer(c, events) is ans
    assert "Usa prune [1]." in c.export_text()


def test_render_final_text_replaces_partial():
    events = iter([Status("pensando"), TextDelta("Texto parcial"), Done(Answer(engine.REFUSAL_TEXT, []))])
    c = _console()
    terminal.render_answer(c, events)
    assert c.export_text().rstrip().endswith(engine.REFUSAL_TEXT)


def test_render_interrupt_before_text():
    def gen():
        yield Status("buscando")
        raise KeyboardInterrupt

    g = gen()
    c = _console()
    assert terminal.render_answer(c, g) is None
    assert "(respuesta cortada)" in c.export_text()
    assert inspect.getgeneratorstate(g) == "GEN_CLOSED"


def test_render_interrupt_after_done_returns_answer():
    # Ctrl+C justo después de Done: el turno ya está guardado, no es una respuesta cortada
    ans = Answer("Usa prune [1].", _sources(1))

    def gen():
        yield TextDelta("Usa prune [1].")
        yield Done(ans)
        raise KeyboardInterrupt

    c = _console()
    assert terminal.render_answer(c, gen()) is ans
    assert "(respuesta cortada)" not in c.export_text()


def test_render_interrupt_while_stopping_live(monkeypatch):
    class StopInterrupted(_FakeLive):
        def stop(self):
            if not getattr(self, "interrupted", False):
                self.interrupted = True
                raise KeyboardInterrupt

    monkeypatch.setattr(terminal, "Live", StopInterrupted)
    ans = Answer("abc", [])
    assert terminal.render_answer(_console(), iter([TextDelta("abc"), Done(ans)])) is ans


def test_render_long_answer_not_cropped():
    long = "\n\n".join(f"línea {i}" for i in range(40))
    c = _console(height=10)
    terminal.render_answer(c, iter([TextDelta("línea 0"), Done(Answer(long, []))]))
    assert "línea 39" in c.export_text()


def test_sources_only_cited():
    c = _console()
    terminal.render_sources(c, Answer("x", _sources(6)), only={1, 3})
    out = c.export_text()
    assert "[1]" in out and "[3]" in out and "[2]" not in out


def test_welcome_empty_index():
    c = _console()
    terminal.render_welcome(c, "V", {}, "claude-haiku-5-5")
    assert "ejecuta python ingest.py" in c.export_text()
    c = _console()
    terminal.render_welcome(c, "V", {"a.md": 2, "b.md": 1}, "claude-haiku-5-5")
    assert "2 notas" in c.export_text()


def test_fragment_invalid():
    c = _console()
    terminal.render_fragment(c, Answer("x", _sources(2)), "abc")
    assert "entre 1 y" in c.export_text()


def test_fragment_with_brackets_in_source():
    src = [NodeWithScore(node=TextNode(text="hola", metadata={"source": "pdfs/[/draft] x.pdf"}), score=.5)]
    c = _console()
    terminal.render_fragment(c, Answer("x", src), "1")
    assert "[/draft] x.pdf" in c.export_text()


class _FakeLive:
    instances = []

    def __init__(self, renderable, **kw):
        self.kw, self.updates = kw, []
        _FakeLive.instances.append(self)

    def start(self):
        pass

    def stop(self):
        pass

    def update(self, renderable, refresh=False):
        self.updates.append(refresh)


def test_streaming_live_does_not_overflow_or_force_refresh(monkeypatch):
    _FakeLive.instances.clear()
    monkeypatch.setattr(terminal, "Live", _FakeLive)
    events = iter([TextDelta("a"), TextDelta("b"), TextDelta("c"), Done(Answer("abc", []))])
    terminal.render_answer(_console(), events)
    live = _FakeLive.instances[0]
    assert live.kw["vertical_overflow"] != "visible"   # evita copias repetidas en el scrollback
    assert live.updates == [False, False, True]        # solo el texto final fuerza repintado
