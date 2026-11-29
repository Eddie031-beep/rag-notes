"""Chat por terminal con tus notas.

Comandos:  /fuentes     muestra los fragmentos usados en la última respuesta
           /fuentes N   muestra entero el fragmento N
           /notas       lista todas las notas indexadas
           /reset       olvida el historial de la conversación
           /ayuda       muestra los comandos
           /salir       terminar
"""
import os
import re
import sys

import anthropic

import config
from rag.engine import NotesChat, obsidian_link
from rag.index import list_notes


def cited(answer) -> set[int]:
    """Números de fuente que Claude citó en la respuesta, ej. {1, 3}."""
    return {int(i) for i in re.findall(r"\[(\d+)\]", answer.text) if 1 <= int(i) <= len(answer.sources)}


def print_sources(answer, verbose: bool = False, only: set[int] | None = None) -> None:
    seen = set()
    print("\nFuentes:")
    for i, n in enumerate(answer.sources, 1):
        if only is not None and i not in only:
            continue
        meta = n.node.metadata
        src = meta.get("source", "?")
        page = f" p.{meta['page']}" if "page" in meta else ""
        section = f" › {meta['header_path'].strip('/')}" if meta.get("header_path", "/") != "/" else ""
        print(f"  [{i}] {src}{page}{section}  (score {n.score:.2f})")
        if src.endswith(".md") and src not in seen:
            print(f"      {obsidian_link(src)}")
            seen.add(src)
        if verbose:
            snippet = n.node.get_content().replace("\n", " ")[:220]
            print(f"      “{snippet}…”")


HELP = """Comandos:
  /fuentes     fragmentos usados en la última respuesta
  /fuentes N   fragmento N entero
  /notas       todas las notas indexadas
  /reset       olvidar el historial
  /ayuda       esta ayuda
  /salir       terminar
Cualquier otro texto es una pregunta sobre tus notas."""


def print_fragment(answer, arg: str) -> None:
    if not arg.isdigit() or not 1 <= int(arg) <= len(answer.sources):
        print(f"Usa /fuentes N con N entre 1 y {len(answer.sources)}.")
        return
    n = answer.sources[int(arg) - 1]
    print(f"\n[{arg}] {n.node.metadata.get('source', '?')}  (score {n.score:.2f})\n")
    print(n.node.get_content())


def print_notes() -> None:
    notes = list_notes()
    if not notes:
        print("No hay notas indexadas. Ejecuta: python ingest.py")
        return
    print(f"{len(notes)} notas indexadas ({sum(notes.values())} fragmentos):")
    folder = None
    for src, chunks in notes.items():
        parent, _, name = src.rpartition("/")
        if parent != folder:
            folder = parent
            print(f"\n  {parent or '(raíz)'}/")
        print(f"    {name}  ({chunks})")


def handle_command(q: str, chat: NotesChat, last) -> bool:
    """Ejecuta un /comando. Devuelve False si hay que salir."""
    cmd, _, arg = q.partition(" ")
    arg = arg.strip()
    if cmd == "/salir":
        return False
    if cmd == "/reset":
        chat.reset()
        print("Historial borrado.")
    elif cmd == "/notas":
        print_notes()
    elif cmd == "/fuentes":
        if not last or not last.sources:
            print("Todavía no hay fuentes: haz una pregunta primero.")
        elif arg:
            print_fragment(last, arg)
        else:
            print_sources(last, verbose=True)
    else:
        # /ayuda o un comando desconocido: no se envía a Claude
        if cmd != "/ayuda":
            print(f"Comando desconocido: {cmd}")
        print(HELP)
    print()
    return True


def main() -> None:
    if not os.getenv("ANTHROPIC_API_KEY"):
        sys.exit("Falta ANTHROPIC_API_KEY (ponla en .env)")

    chat = NotesChat()
    print(f"Chat con tu bóveda '{config.VAULT_NAME}' · modelo {config.CLAUDE_MODEL}")
    print("Escribe tu pregunta (/ayuda para ver los comandos)\n")

    last = None
    while True:
        try:
            q = input("Tú › ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            continue
        if q.startswith("/"):
            if not handle_command(q, chat, last):
                break
            continue

        try:
            last = chat.ask(q)
        except anthropic.AuthenticationError:
            sys.exit("ANTHROPIC_API_KEY no es válida (revisa .env)")
        except anthropic.NotFoundError:
            sys.exit(f"El modelo '{config.CLAUDE_MODEL}' no existe (revisa CLAUDE_MODEL en .env)")
        except anthropic.RateLimitError:
            print("\nLímite de peticiones alcanzado. Espera un momento y vuelve a preguntar.\n")
            continue
        except anthropic.APIStatusError as e:
            print(f"\nError de la API ({e.status_code}): {e.message}\n")
            continue
        except anthropic.APIConnectionError:
            print("\nNo se pudo conectar con la API. Revisa tu conexión.\n")
            continue
        print(f"\nIA › {last.text}")
        # Debajo de la respuesta solo las fuentes citadas; /fuentes muestra todas
        used = cited(last)
        if used:
            print_sources(last, only=used)
        if last.sources and len(used) < len(last.sources):
            print(f"\n  ({len(last.sources)} fragmentos consultados · /fuentes para verlos todos)")
        print()


if __name__ == "__main__":
    main()
