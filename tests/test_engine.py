import signal
import threading
import time

import anthropic
import httpx2
import pytest
from llama_index.core.schema import NodeWithScore, TextNode

from rag import engine
from rag.engine import Done, Status, TextDelta
from tests.fakes import FakeStream, msg


def _answer_call(chat):
    return [kw for kind, kw in chat.client.calls if kind == "stream"][-1]


def _stream(text, stop="end_turn"):
    """Stream que entrega `text` en dos trozos y termina con ese mensaje."""
    half = len(text) // 2
    return FakeStream([text[:half], text[half:]], final=msg(stop, ("text", text)))


def test_ask_sends_haiku_request(chat):
    chat.client.streams.append(FakeStream(["Usa ", "prune [1]."], final=msg("end_turn", ("thinking", ""), ("text", "Usa prune [1]."))))
    a = chat.ask("¿Cómo limpio Docker?")
    req = _answer_call(chat)
    assert a.text == "Usa prune [1]."
    assert req["model"] == "claude-haiku-5-5"
    assert req["output_config"] == {"effort": "medium"}
    assert not {"temperature", "top_p", "top_k"} & req.keys()
    assert a.sources[0].node.metadata["source"] == "docker.md"


def test_follow_up_condensed_with_low_effort(chat):
    chat.client.streams.append(_stream("Usa prune [1]."))
    chat.ask("¿Cómo limpio Docker?")
    chat.client.replies.append(msg("end_turn", ("text", "¿Qué hace docker system prune -a?")))
    chat.client.streams.append(_stream("Borra imágenes [1]."))
    chat.ask("¿y eso qué hace?")
    cond, ans = chat.client.calls[-2][1], chat.client.calls[-1][1]
    assert cond["output_config"] == {"effort": "low"} and "system" not in cond
    assert [m["role"] for m in ans["messages"]] == ["user", "assistant", "user"]
    assert "<interpretacion>" in ans["messages"][-1]["content"]


def test_refusal_not_stored(chat):
    chat.client.streams.append(FakeStream([], final=msg("refusal")))
    a = chat.ask("algo")
    assert a.text == engine.REFUSAL_TEXT
    assert chat.history == []


def test_max_tokens_note(chat):
    chat.client.streams.append(_stream("Parcial", stop="max_tokens"))
    a = chat.ask("algo largo")
    assert a.text.startswith("Parcial") and a.text.endswith(engine.TRUNCATED_NOTE)


def test_history_cites_by_name(chat):
    chat.client.streams.append(_stream("Usa prune [1]."))
    chat.ask("¿Cómo limpio Docker?")
    stored = chat.history[-1]["content"]
    assert "[docker]" in stored and "[1]" not in stored


def _node(src, score, title=None, **meta):
    md = {"source": src, "title": title or src, **meta}
    return NodeWithScore(node=TextNode(text="x", metadata=md), score=score)


def test_cite_by_name():
    ns = [_node("a.md", .9, "Docker - Chuleta"), _node("b.md", .8, "Retro"),
          _node("c.pdf", .7, "Manual", page=4)]
    assert engine.cite_by_name("Usa prune [1][1]. Ver [2][3] y [9].", ns) == \
        "Usa prune [Docker - Chuleta]. Ver [Retro][Manual p.4] y [9]."


def test_diversify():
    many = [_node("a.md", .9 - i / 100) for i in range(5)] + [_node("b.md", .5), _node("c.md", .4)]
    picked = engine.diversify(many, top_k=6, max_per_note=3)
    assert [n.node.metadata["source"] for n in picked] == ["a.md"] * 3 + ["b.md", "c.md"]
    assert len(engine.diversify(many, top_k=2, max_per_note=3)) == 2


def test_ask_stream_event_order(chat):
    chat.client.streams.append(FakeStream(["Usa ", "prune [1]."], final=msg("end_turn", ("text", "Usa prune [1]."))))
    events = list(chat.ask_stream("¿Cómo limpio Docker?"))
    assert events[:4] == [Status("buscando"), Status("pensando"), TextDelta("Usa "), TextDelta("prune [1].")]
    assert isinstance(events[4], Done) and events[4].answer.text == "Usa prune [1]."
    req = _answer_call(chat)
    assert req["system"] == engine.SYSTEM_PROMPT and req["max_tokens"] == engine.ANSWER_MAX_TOKENS


def test_ask_stream_no_results_skips_api(chat, monkeypatch):
    monkeypatch.setattr(chat.retriever, "retrieve", lambda q: [])
    events = list(chat.ask_stream("¿capital de Francia?"))
    assert events[0] == Status("buscando")
    assert isinstance(events[-1], Done) and events[-1].answer.text == engine.NO_RESULTS_TEXT
    assert chat.client.calls == []


def test_ask_stream_refusal_after_partial_text(chat):
    chat.client.streams.append(FakeStream(["Hola"], final=msg("refusal")))
    done = list(chat.ask_stream("algo"))[-1]
    assert done.answer.text == engine.REFUSAL_TEXT
    assert chat.history == []


def _eventually(cond, seconds=3.0):
    """El stream se lee en un hilo: se cierra poco después, no en el mismo instante."""
    deadline = time.monotonic() + seconds
    while not cond() and time.monotonic() < deadline:
        time.sleep(0.02)
    return cond()


def test_ask_stream_closed_early_leaves_history(chat):
    stream = FakeStream(["Usa ", "prune"], final=msg("end_turn", ("text", "Usa prune")))
    chat.client.streams.append(stream)
    gen = chat.ask_stream("¿Cómo limpio Docker?")
    for ev in gen:
        if isinstance(ev, TextDelta):
            break
    gen.close()
    assert _eventually(lambda: stream.closed)
    assert chat.history == []


def test_ctrl_c_arrives_while_api_is_silent(chat):
    # En Windows, Ctrl+C no llega mientras el hilo principal está bloqueado leyendo
    # el socket: tardaba hasta el siguiente dato de la API. Debe llegar al momento.
    gate = threading.Event()
    stream = FakeStream(["Hola"], final=msg("end_turn", ("text", "Hola")), gate=gate)
    chat.client.streams.append(stream)
    threading.Timer(0.3, signal.raise_signal, args=(signal.SIGINT,)).start()
    t0 = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        list(chat.ask_stream("¿Cómo limpio Docker?"))
    assert time.monotonic() - t0 < 1.0
    gate.set()
    assert _eventually(lambda: stream.closed)  # el hilo cierra el stream al despertar
    assert chat.history == []


def test_ask_stream_api_error_leaves_history(chat):
    err = anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages"))
    chat.client.streams.append(FakeStream(["a"], final=None, raise_after=1, exc=err))
    with pytest.raises(anthropic.APIConnectionError):
        list(chat.ask_stream("algo"))
    assert chat.history == []


def test_follow_up_sees_previous_sources_numbered(chat):
    chat.client.streams.append(_stream("Usa prune [1]."))
    first = chat.ask("¿Cómo limpio Docker?")
    chat.client.replies.append(msg("end_turn", ("text", "Limpieza de Docker")))
    chat.client.streams.append(_stream("Ok [1]."))
    chat.ask("háblame de la nota 2")
    condense_prompt = [kw for kind, kw in chat.client.calls if kind == "create"][-1]["messages"][0]["content"]
    second_src = engine.source_name(first.sources[1])
    assert f"[2] {second_src}" in condense_prompt
