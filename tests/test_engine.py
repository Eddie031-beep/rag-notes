from llama_index.core.schema import NodeWithScore, TextNode

from rag import engine
from tests.fakes import msg


def _answer_call(chat):
    return [kw for kind, kw in chat.client.calls if kind == "create" and "system" in kw][-1]


def test_ask_sends_haiku_request(chat):
    chat.client.replies.append(msg("end_turn", ("thinking", ""), ("text", "Usa prune [1].")))
    a = chat.ask("¿Cómo limpio Docker?")
    req = _answer_call(chat)
    assert a.text == "Usa prune [1]."
    assert req["model"] == "claude-haiku-5-5"
    assert req["output_config"] == {"effort": "medium"}
    assert not {"temperature", "top_p", "top_k"} & req.keys()
    assert a.sources[0].node.metadata["source"] == "docker.md"


def test_follow_up_condensed_with_low_effort(chat):
    chat.client.replies.append(msg("end_turn", ("text", "Usa prune [1].")))
    chat.ask("¿Cómo limpio Docker?")
    chat.client.replies += [
        msg("end_turn", ("text", "¿Qué hace docker system prune -a?")),
        msg("end_turn", ("text", "Borra imágenes [1].")),
    ]
    chat.ask("¿y eso qué hace?")
    cond, ans = chat.client.calls[-2][1], chat.client.calls[-1][1]
    assert cond["output_config"] == {"effort": "low"} and "system" not in cond
    assert [m["role"] for m in ans["messages"]] == ["user", "assistant", "user"]
    assert "<interpretacion>" in ans["messages"][-1]["content"]


def test_refusal_not_stored(chat):
    chat.client.replies.append(msg("refusal"))
    a = chat.ask("algo")
    assert a.text == engine.REFUSAL_TEXT
    assert chat.history == []


def test_max_tokens_note(chat):
    chat.client.replies.append(msg("max_tokens", ("text", "Parcial")))
    a = chat.ask("algo largo")
    assert a.text.startswith("Parcial") and a.text.endswith(engine.TRUNCATED_NOTE)


def test_history_cites_by_name(chat):
    chat.client.replies.append(msg("end_turn", ("text", "Usa prune [1].")))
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
