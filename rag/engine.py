"""Motor de preguntas: recupera fragmentos de tu bóveda y Claude responde SOLO con eso.

LlamaIndex se usa solo para recuperar (ChromaDB + embeddings). Las llamadas a Claude
van por el SDK oficial `anthropic`, que expone lo propio de Claude Haiku 5.5:
`effort`, thinking adaptativo y `stop_reason` (incluido "refusal").
"""
import queue
import re
import threading
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import TypeVar
from urllib.parse import quote

import anthropic
from anthropic.types import Message, MessageParam
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.schema import NodeWithScore

import config
from rag.index import get_index

SYSTEM_PROMPT = """Eres el asistente personal de conocimiento del usuario. Respondes \
ÚNICAMENTE con la información de los fragmentos de sus notas que se te entregan.

Cada mensaje del usuario trae los fragmentos dentro de <fragmentos>. Si su mensaje es \
corto o depende de la conversación ("1", "sí", "el de Docker"), puede venir también \
<interpretacion>: lo que significa según el historial. Úsala para entenderlo y responde \
directamente, sin mencionar las etiquetas ni decir que no entiendes el mensaje.

Reglas:
- Cita cada afirmación con el número de la fuente entre corchetes, ej. [1] o [2][3].
- Si los fragmentos no contienen la respuesta, dilo claramente ("No encontré eso en \
tus notas") y, si sirve, menciona qué temas relacionados sí aparecen. No inventes ni \
completes con conocimiento general.
- Si las notas se contradicen, señálalo y cita ambas.
- La numeración [n] vale solo para los fragmentos del mensaje actual. En tus respuestas \
anteriores del historial las fuentes aparecen por nombre de nota, ej. [Docker - Chuleta]. \
Que una nota citada antes no esté entre los fragmentos actuales no significa que aquella \
respuesta estuviera mal: no la corrijas por eso.
- Solo ves algunos fragmentos, no toda la bóveda. Si te preguntan qué contiene en \
general, dilo y sugiere el comando /notas, que lista todas las notas indexadas.
- Responde en el idioma de la pregunta, de forma directa y concisa."""

CONDENSE_PROMPT = """Dado el historial y una pregunta de seguimiento, reescríbela como \
una pregunta independiente y completa para buscar en las notas. Devuelve solo la pregunta.

Historial:
{history}

Fuentes numeradas de la última respuesta (si dice "la nota 2" o "el 5", se refiere a estas):
{sources}

Pregunta de seguimiento: {question}
Pregunta independiente:"""

# El thinking de Haiku 5.5 cuenta dentro de max_tokens: hay que dejarle margen.
CONDENSE_MAX_TOKENS = 1024
ANSWER_MAX_TOKENS = 16000

REFUSAL_TEXT = "Claude no ha querido responder a esta pregunta. Prueba a reformularla."
TRUNCATED_NOTE = "\n\n(Respuesta cortada: se alcanzó el límite de tokens.)"
NO_RESULTS_TEXT = "No encontré nada relevante en tus notas sobre eso."


@dataclass
class Answer:
    text: str
    sources: list[NodeWithScore]


@dataclass
class Status:
    step: str  # "buscando" | "pensando"


@dataclass
class TextDelta:
    text: str


@dataclass
class Done:
    answer: Answer


Event = Status | TextDelta | Done


T = TypeVar("T")
_END = object()


def in_background(items: Iterator[T]) -> Iterator[T]:
    """Recorre `items` en otro hilo y entrega aquí lo que produzca.

    En Windows, Ctrl+C no llega mientras el hilo principal está bloqueado leyendo un
    socket: esperaba al siguiente dato de la API (segundos). Así el hilo principal solo
    espera en una cola con timeout corto y el Ctrl+C llega al momento. Si se deja de
    leer antes de acabar, el hilo cierra `items` (y con él la conexión) en cuanto
    vuelve de su lectura; sus errores se relanzan aquí."""
    results: queue.Queue = queue.Queue()
    stop = threading.Event()

    def work() -> None:
        try:
            for item in items:
                if stop.is_set():
                    break
                results.put((item, None))
            results.put((_END, None))
        except BaseException as e:  # noqa: BLE001 - se relanza en el hilo principal
            results.put((_END, e))
        finally:
            close = getattr(items, "close", None)
            if close:
                close()

    threading.Thread(target=work, daemon=True).start()
    try:
        while True:
            try:
                item, error = results.get(timeout=0.1)
            except queue.Empty:
                continue
            if error is not None:
                raise error
            if item is _END:
                return
            yield item
    finally:
        stop.set()


def _once(fn: Callable[[], T]) -> Iterator[T]:
    yield fn()


def call_in_background(fn: Callable[[], T]) -> T:
    """Llama a `fn` en otro hilo sin bloquear Ctrl+C (ver in_background)."""
    return next(in_background(_once(fn)))


def _text_of(response: Message) -> str:
    """Une los bloques de texto. La respuesta puede empezar con bloques `thinking`."""
    return "".join(b.text for b in response.content if b.type == "text").strip()


CITATION = re.compile(r"\[(\d+)\]")
REPEATED_CITATION = re.compile(r"(\[[^\[\]]+\])(?:\1)+")


def source_name(node: NodeWithScore) -> str:
    meta = node.node.metadata
    page = f" p.{meta['page']}" if "page" in meta else ""
    return f"{meta.get('title') or meta.get('source', '?')}{page}"


def cite_by_name(text: str, nodes: list[NodeWithScore]) -> str:
    """'[2][3]' -> '[Docker - Chuleta]'. Los números solo valen dentro de un turno;
    en el historial se guardan nombres para que Claude no los confunda con los nuevos."""

    def repl(m: re.Match) -> str:
        i = int(m.group(1))
        return f"[{source_name(nodes[i - 1])}]" if 1 <= i <= len(nodes) else m.group(0)

    return REPEATED_CITATION.sub(r"\1", CITATION.sub(repl, text))


def _describe(i: int, node: NodeWithScore) -> str:
    """'[2] Docker - Chuleta › Limpieza: Borrar contenedores parados…' para el condensado."""
    hp = node.node.metadata.get("header_path", "/").strip("/").split("/")[-1]
    snippet = " ".join(node.node.get_content().split())[:80]
    return f"[{i}] {source_name(node)}{f' › {hp}' if hp else ''}: {snippet}…"


def diversify(nodes: list[NodeWithScore], top_k: int, max_per_note: int) -> list[NodeWithScore]:
    """Los top_k mejores, con como mucho max_per_note fragmentos de una misma nota."""
    per_note: Counter[str] = Counter()
    picked = []
    for n in sorted(nodes, key=lambda n: n.score or 0.0, reverse=True):
        src = n.node.metadata.get("source", "?")
        if per_note[src] < max_per_note:
            per_note[src] += 1
            picked.append(n)
        if len(picked) == top_k:
            break
    return picked


@dataclass
class NotesChat:
    history: list[MessageParam] = field(default_factory=list)
    max_turns: int = 4  # turnos previos que se envían a Claude
    last_sources: list[NodeWithScore] = field(default_factory=list)

    def __post_init__(self) -> None:
        # Lee ANTHROPIC_API_KEY del entorno (.env). Reintenta 429/5xx por su cuenta.
        self.client = anthropic.Anthropic()
        # Se piden candidatos de más para poder limitar fragmentos por nota
        self.retriever = get_index().as_retriever(similarity_top_k=config.TOP_K * 3)
        self.filter = SimilarityPostprocessor(similarity_cutoff=config.MIN_SCORE)

    def _create(self, messages: list[MessageParam], effort: str, max_tokens: int, **kw) -> Message:
        # Sin temperature/top_p/top_k: Claude Haiku 5.5 devuelve 400 si se envían.
        return self.client.messages.create(
            model=config.CLAUDE_MODEL,
            max_tokens=max_tokens,
            output_config={"effort": effort},
            messages=messages,
            **kw,
        )

    def _standalone(self, question: str) -> str:
        """Convierte '¿y eso cómo se configura?' en una pregunta buscable."""
        if not self.history:
            return question
        hist = "\n".join(f"{m['role']}: {m['content']}" for m in self.history[-4:])
        sources = "\n".join(_describe(i, n) for i, n in enumerate(self.last_sources, 1)) or "(ninguna)"
        prompt = CONDENSE_PROMPT.format(history=hist, sources=sources, question=question)
        response = self._create(
            [{"role": "user", "content": prompt}],
            effort=config.CONDENSE_EFFORT,
            max_tokens=CONDENSE_MAX_TOKENS,
        )
        if response.stop_reason != "end_turn":
            return question  # rechazo o corte: buscar con la pregunta original
        return _text_of(response) or question

    def _search(self, question: str) -> tuple[str, list[NodeWithScore]]:
        query = self._standalone(question)
        nodes = self.filter.postprocess_nodes(self.retriever.retrieve(query))
        return query, diversify(nodes, config.TOP_K, config.MAX_PER_NOTE)

    def _stream_reply(self, messages: list[MessageParam]) -> Iterator[TextDelta | Message]:
        """Deltas de texto y, al final, el Message completo. Corre en otro hilo
        (in_background): no toca el historial, eso lo hace ask_stream al terminar."""
        # Sin temperature/top_p/top_k: Claude Haiku 5.5 devuelve 400 si se envían.
        with self.client.messages.stream(
            model=config.CLAUDE_MODEL,
            max_tokens=ANSWER_MAX_TOKENS,
            output_config={"effort": config.ANSWER_EFFORT},
            system=SYSTEM_PROMPT,
            messages=messages,
        ) as stream:
            for text in stream.text_stream:
                yield TextDelta(text)
            yield stream.get_final_message()

    def ask_stream(self, question: str) -> Iterator[Event]:
        """Responde en streaming: Status("buscando"), Status("pensando"), TextDelta...
        y al final Done(Answer). El historial solo se actualiza si el stream termina:
        cerrar el generador (Ctrl+C) o un error a mitad no dejan rastro."""
        yield Status("buscando")
        # Condensar y buscar bloquean (red, embeddings): en otro hilo para que Ctrl+C llegue
        query, nodes = call_in_background(lambda: self._search(question))

        if not nodes:
            yield Done(Answer(NO_RESULTS_TEXT, []))
            return

        context = "\n\n".join(
            f"[{i}] (fuente: {n.node.metadata.get('source')})\n{n.node.get_content()}"
            for i, n in enumerate(nodes, 1)
        )
        # La pregunta reescrita no solo sirve para buscar: Claude también la necesita
        # para entender respuestas cortas como "1" o "el de Docker".
        meaning = f"\n\n<interpretacion>{query}</interpretacion>" if query != question else ""
        messages: list[MessageParam] = [
            *self.history[-self.max_turns * 2 :],
            {
                "role": "user",
                "content": f"<fragmentos>\n{context}\n</fragmentos>{meaning}\n\n{question}",
            },
        ]

        yield Status("pensando")
        response = None
        for item in in_background(self._stream_reply(messages)):
            if isinstance(item, TextDelta):
                yield item
            else:
                response = item

        if response.stop_reason == "refusal":
            # Haiku 5.5 no tiene fallback en servidor: no se guarda en el historial.
            yield Done(Answer(REFUSAL_TEXT, nodes))
            return

        reply = _text_of(response)
        if response.stop_reason == "max_tokens":
            reply += TRUNCATED_NOTE

        # En el historial guardamos la pregunta "limpia", no los fragmentos (ahorra tokens),
        # y la respuesta con las citas por nombre de nota en vez de por número.
        self.history += [
            {"role": "user", "content": question},
            {"role": "assistant", "content": cite_by_name(reply, nodes)},
        ]
        self.last_sources = nodes  # para entender "la nota 2" en la siguiente pregunta
        yield Done(Answer(reply, nodes))

    def ask(self, question: str) -> Answer:
        """Versión sin streaming: consume ask_stream y devuelve la respuesta final."""
        for event in self.ask_stream(question):
            if isinstance(event, Done):
                return event.answer
        raise RuntimeError("ask_stream terminó sin Done")

    def reset(self) -> None:
        self.history.clear()
        self.last_sources = []


def obsidian_link(source: str) -> str:
    """Link que abre la nota directamente en Obsidian."""
    file = source.removesuffix(".md")
    return f"obsidian://open?vault={quote(config.VAULT_NAME)}&file={quote(file, safe='')}"
