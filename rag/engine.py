"""Motor de preguntas: recupera fragmentos de tu bóveda y Claude responde SOLO con eso.

LlamaIndex se usa solo para recuperar (ChromaDB + embeddings). Las llamadas a Claude
van por el SDK oficial `anthropic`, que expone lo propio de Claude Haiku 5.5:
`effort`, thinking adaptativo y `stop_reason` (incluido "refusal").
"""
from dataclasses import dataclass, field
from urllib.parse import quote

import anthropic
from anthropic.types import Message, MessageParam
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.schema import NodeWithScore

import config
from rag.index import get_index

SYSTEM_PROMPT = """Eres el asistente personal de conocimiento del usuario. Respondes \
ÚNICAMENTE con la información de los fragmentos de sus notas que se te entregan.

Reglas:
- Cita cada afirmación con el número de la fuente entre corchetes, ej. [1] o [2][3].
- Si los fragmentos no contienen la respuesta, dilo claramente ("No encontré eso en \
tus notas") y, si sirve, menciona qué temas relacionados sí aparecen. No inventes ni \
completes con conocimiento general.
- Si las notas se contradicen, señálalo y cita ambas.
- Responde en el idioma de la pregunta, de forma directa y concisa."""

CONDENSE_PROMPT = """Dado el historial y una pregunta de seguimiento, reescríbela como \
una pregunta independiente y completa para buscar en las notas. Devuelve solo la pregunta.

Historial:
{history}

Pregunta de seguimiento: {question}
Pregunta independiente:"""

# El thinking de Haiku 5.5 cuenta dentro de max_tokens: hay que dejarle margen.
CONDENSE_MAX_TOKENS = 1024
ANSWER_MAX_TOKENS = 16000

REFUSAL_TEXT = "Claude no ha querido responder a esta pregunta. Prueba a reformularla."
TRUNCATED_NOTE = "\n\n(Respuesta cortada: se alcanzó el límite de tokens.)"


@dataclass
class Answer:
    text: str
    sources: list[NodeWithScore]


def _text_of(response: Message) -> str:
    """Une los bloques de texto. La respuesta puede empezar con bloques `thinking`."""
    return "".join(b.text for b in response.content if b.type == "text").strip()


@dataclass
class NotesChat:
    history: list[MessageParam] = field(default_factory=list)
    max_turns: int = 4  # turnos previos que se envían a Claude

    def __post_init__(self) -> None:
        # Lee ANTHROPIC_API_KEY del entorno (.env). Reintenta 429/5xx por su cuenta.
        self.client = anthropic.Anthropic()
        self.retriever = get_index().as_retriever(similarity_top_k=config.TOP_K)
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
        prompt = CONDENSE_PROMPT.format(history=hist, question=question)
        response = self._create(
            [{"role": "user", "content": prompt}],
            effort=config.CONDENSE_EFFORT,
            max_tokens=CONDENSE_MAX_TOKENS,
        )
        if response.stop_reason != "end_turn":
            return question  # rechazo o corte: buscar con la pregunta original
        return _text_of(response) or question

    def ask(self, question: str) -> Answer:
        query = self._standalone(question)
        nodes = self.filter.postprocess_nodes(self.retriever.retrieve(query))

        if not nodes:
            return Answer("No encontré nada relevante en tus notas sobre eso.", [])

        context = "\n\n".join(
            f"[{i}] (fuente: {n.node.metadata.get('source')})\n{n.node.get_content()}"
            for i, n in enumerate(nodes, 1)
        )
        messages: list[MessageParam] = [
            *self.history[-self.max_turns * 2 :],
            {
                "role": "user",
                "content": f"Fragmentos de mis notas:\n\n{context}\n\n---\nPregunta: {question}",
            },
        ]
        response = self._create(
            messages,
            effort=config.ANSWER_EFFORT,
            max_tokens=ANSWER_MAX_TOKENS,
            system=SYSTEM_PROMPT,
        )

        if response.stop_reason == "refusal":
            # Haiku 5.5 no tiene fallback en servidor: no se guarda en el historial.
            return Answer(REFUSAL_TEXT, nodes)

        reply = _text_of(response)
        if response.stop_reason == "max_tokens":
            reply += TRUNCATED_NOTE

        # En el historial guardamos la pregunta "limpia", no los fragmentos (ahorra tokens)
        self.history += [
            {"role": "user", "content": question},
            {"role": "assistant", "content": reply},
        ]
        return Answer(reply, nodes)

    def reset(self) -> None:
        self.history.clear()


def obsidian_link(source: str) -> str:
    """Link que abre la nota directamente en Obsidian."""
    file = source.removesuffix(".md")
    return f"obsidian://open?vault={quote(config.VAULT_NAME)}&file={quote(file, safe='')}"
