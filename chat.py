"""Chat por terminal con tus notas.

Comandos:  /fuentes  muestra los fragmentos usados en la última respuesta
           /reset    olvida el historial de la conversación
           /salir    termina
"""
import os
import sys

import config
from rag.engine import NotesChat, obsidian_link


def print_sources(answer, verbose: bool = False) -> None:
    seen = set()
    print("\nFuentes:")
    for i, n in enumerate(answer.sources, 1):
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


def main() -> None:
    if not os.getenv("ANTHROPIC_API_KEY"):
        sys.exit("Falta ANTHROPIC_API_KEY (ponla en .env)")

    chat = NotesChat()
    print(f"Chat con tu bóveda '{config.VAULT_NAME}' · modelo {config.CLAUDE_MODEL}")
    print("Escribe tu pregunta (/fuentes, /reset, /salir)\n")

    last = None
    while True:
        try:
            q = input("Tú › ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            continue
        if q == "/salir":
            break
        if q == "/reset":
            chat.reset()
            print("Historial borrado.\n")
            continue
        if q == "/fuentes":
            if last:
                print_sources(last, verbose=True)
            print()
            continue

        last = chat.ask(q)
        print(f"\nIA › {last.text}")
        if last.sources:
            print_sources(last)
        print()


if __name__ == "__main__":
    main()
