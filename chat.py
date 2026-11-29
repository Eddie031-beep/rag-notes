"""Chat por terminal con tus notas.

Comandos:  /fuentes     muestra los fragmentos usados en la última respuesta
           /fuentes N   muestra entero el fragmento N
           /notas       lista todas las notas indexadas
           /limpiar     borra la pantalla y empieza conversación nueva (alias /reset)
           /ayuda       muestra los comandos
           /salir       terminar
Atajos:    ↑↓ historial · Tab completa /comandos · Ctrl+L limpiar
           Ctrl+C corta la respuesta · Ctrl+D salir
"""
import os
import sys

import anthropic
from prompt_toolkit import PromptSession
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from rich.console import Console
from rich.text import Text

import config
from rag.engine import Answer, NotesChat
from rag.index import list_notes
from rag.terminal import (
    cited,
    render_answer,
    render_consulted_hint,
    render_error,
    render_fragment,
    render_help,
    render_notes,
    render_sources,
    render_welcome,
)

COMMANDS = ["/fuentes", "/notas", "/limpiar", "/ayuda", "/salir"]
HISTORY_FILE = ".chat_history"


class CommandCompleter(Completer):
    """Completa /comandos; con texto normal no sugiere nada."""

    def get_completions(self, document, complete_event):
        text = document.text_before_cursor
        if not text.startswith("/") or " " in text:
            return
        for cmd in COMMANDS:
            if cmd.startswith(text):
                yield Completion(cmd, start_position=-len(text))


def make_session() -> PromptSession:
    keys = KeyBindings()

    @keys.add("c-l")
    def _(event):
        event.app.exit(result="/limpiar")

    return PromptSession(
        history=FileHistory(HISTORY_FILE),
        completer=CommandCompleter(),
        key_bindings=keys,
        bottom_toolbar="↑↓ historial · Tab completa /comandos · Ctrl+L limpiar",
    )


def welcome(console: Console) -> None:
    render_welcome(console, config.VAULT_NAME, list_notes(), config.CLAUDE_MODEL)


def handle_command(q: str, chat, last: Answer | None, console: Console) -> bool:
    """Ejecuta un /comando. Devuelve False si hay que salir."""
    cmd, _, arg = q.partition(" ")
    arg = arg.strip()
    if cmd == "/salir":
        return False
    if cmd in ("/limpiar", "/reset"):
        console.clear()
        chat.reset()
        welcome(console)
    elif cmd == "/notas":
        render_notes(console, list_notes())
    elif cmd == "/fuentes":
        if not last or not last.sources:
            console.print("Todavía no hay fuentes: haz una pregunta primero.")
        elif arg:
            render_fragment(console, last, arg)
        else:
            render_sources(console, last, verbose=True)
    else:
        if cmd != "/ayuda":
            render_error(console, f"Comando desconocido: {cmd}")
        render_help(console)
    console.print()
    return True


def run_question(q: str, chat, console: Console) -> Answer | None:
    """Pregunta en streaming y pinta la respuesta con sus fuentes citadas."""
    try:
        answer = render_answer(console, chat.ask_stream(q))
    except anthropic.AuthenticationError:
        sys.exit("ANTHROPIC_API_KEY no es válida (revisa .env)")
    except anthropic.NotFoundError:
        sys.exit(f"El modelo '{config.CLAUDE_MODEL}' no existe (revisa CLAUDE_MODEL en .env)")
    except anthropic.RateLimitError:
        render_error(console, "Límite de peticiones alcanzado. Espera un momento y vuelve a preguntar.")
        return None
    except anthropic.APIStatusError as e:
        render_error(console, f"Error de la API ({e.status_code}): {e.message}")
        return None
    except anthropic.APIConnectionError:
        render_error(console, "No se pudo conectar con la API. Revisa tu conexión.")
        return None
    if answer is None:
        return None
    # Debajo de la respuesta solo las fuentes citadas; /fuentes muestra todas
    used = cited(answer)
    console.print()
    if used:
        render_sources(console, answer, only=used)
    render_consulted_hint(console, answer, used)
    return answer


def main() -> None:
    if not os.getenv("ANTHROPIC_API_KEY"):
        sys.exit("Falta ANTHROPIC_API_KEY (ponla en .env)")

    console = Console()
    chat = NotesChat()
    session = make_session()
    welcome(console)

    last = None
    while True:
        try:
            q = session.prompt("Tú › ").strip()
        except KeyboardInterrupt:
            console.print(Text("Ctrl+D o /salir para terminar", style="dim"))
            continue
        except EOFError:
            break
        if not q:
            continue
        if q.startswith("/"):
            if not handle_command(q, chat, last, console):
                break
            continue
        console.print()
        answer = run_question(q, chat, console)
        if answer is not None:
            last = answer
        console.print()


if __name__ == "__main__":
    main()
