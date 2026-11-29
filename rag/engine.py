"""Motor de preguntas: recupera fragmentos de tu bóveda y Claude responde SOLO con eso."""
from dataclasses import dataclass, field
from urllib.parse import quote

from llama_index.core.base.llms.types import ChatMessage, MessageRole
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.schema import NodeWithScore
from llama_index.llms.anthropic import Anthropic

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


@dataclass
class Answer:
    text: str
    sources: list[NodeWithScore]


@dataclass
class NotesChat:
    history: list[ChatMessage] = field(default_factory=list)
    max_turns: int = 4  # turnos previos que se envían a Claude

    def __post_init__(self) -> None:
        self.llm = Anthropic(model=config.CLAUDE_MODEL, max_tokens=1500, temperature=0.1)
        self.retriever = get_index().as_retriever(similarity_top_k=config.TOP_K)
        self.filter = SimilarityPostprocessor(similarity_cutoff=config.MIN_SCORE)

    def _standalone(self, question: str) -> str:
        """Convierte '¿y eso cómo se configura?' en una pregunta buscable."""
        if not self.history:
            return question
        hist = "\n".join(f"{m.role.value}: {m.content}" for m in self.history[-4:])
        out = self.llm.complete(CONDENSE_PROMPT.format(history=hist, question=question))
        return out.text.strip() or question

    def ask(self, question: str) -> Answer:
        query = self._standalone(question)
        nodes = self.filter.postprocess_nodes(self.retriever.retrieve(query))

        if not nodes:
            return Answer("No encontré nada relevante en tus notas sobre eso.", [])

        context = "\n\n".join(
            f"[{i}] (fuente: {n.node.metadata.get('source')})\n{n.node.get_content()}"
            for i, n in enumerate(nodes, 1)
        )
        messages = [
            ChatMessage(role=MessageRole.SYSTEM, content=SYSTEM_PROMPT),
            *self.history[-self.max_turns * 2 :],
            ChatMessage(
                role=MessageRole.USER,
                content=f"Fragmentos de mis notas:\n\n{context}\n\n---\nPregunta: {question}",
            ),
        ]
        reply = self.llm.chat(messages).message.content or ""

        # En el historial guardamos la pregunta "limpia", no los fragmentos (ahorra tokens)
        self.history += [
            ChatMessage(role=MessageRole.USER, content=question),
            ChatMessage(role=MessageRole.ASSISTANT, content=reply),
        ]
        return Answer(reply, nodes)

    def reset(self) -> None:
        self.history.clear()


def obsidian_link(source: str) -> str:
    """Link que abre la nota directamente en Obsidian."""
    file = source.removesuffix(".md")
    return f"obsidian://open?vault={quote(config.VAULT_NAME)}&file={quote(file, safe='')}"
