"""Falsos para probar sin red: cliente de Claude y streams."""
from types import SimpleNamespace


def msg(stop_reason: str, *blocks: tuple[str, str]) -> SimpleNamespace:
    """Mensaje como los del SDK: .stop_reason y .content con bloques .type/.text."""
    return SimpleNamespace(
        stop_reason=stop_reason,
        content=[SimpleNamespace(type=t, text=x) for t, x in blocks],
    )


class FakeStream:
    """Imita `client.messages.stream(...)`: context manager con text_stream."""

    def __init__(self, deltas, final, raise_after=None, exc=None, gate=None):
        self.deltas, self.final = list(deltas), final
        self.raise_after, self.exc = raise_after, exc
        self.gate = gate  # threading.Event: si se da, espera (máx. 2 s) antes del primer delta, como una API lenta
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.closed = True
        return False

    @property
    def text_stream(self):
        if self.gate is not None:
            self.gate.wait(timeout=2)
        for i, d in enumerate(self.deltas):
            if self.raise_after is not None and i == self.raise_after:
                raise self.exc
            yield d
        if self.raise_after is not None and self.raise_after >= len(self.deltas):
            raise self.exc

    def get_final_message(self):
        return self.final


class _Messages:
    def __init__(self, client):
        self._c = client

    def create(self, **kw):
        self._c.calls.append(("create", kw))
        return self._c.replies.pop(0)

    def stream(self, **kw):
        self._c.calls.append(("stream", kw))
        return self._c.streams.pop(0)


class FakeClient:
    def __init__(self):
        self.replies: list = []
        self.streams: list[FakeStream] = []
        self.calls: list[tuple[str, dict]] = []
        self.messages = _Messages(self)
