"""Cómo se ve el chat en la terminal (rich): spinner, streaming en Markdown, recuadros.

Todo recibe la Console para poder probarlo con Console(record=True).
"""
import re
from collections.abc import Iterator

from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text

from rag.engine import Answer, Done, Event, Status, TextDelta, obsidian_link

STATUS_LABELS = {"buscando": "Buscando en tus notas…", "pensando": "Pensando…"}

HELP_LINES = [
    ("/fuentes", "fragmentos usados en la última respuesta"),
    ("/fuentes N", "fragmento N entero"),
    ("/notas", "todas las notas indexadas"),
    ("/limpiar", "borrar la pantalla y empezar conversación nueva"),
    ("/ayuda", "esta ayuda"),
    ("/salir", "terminar"),
]
SHORTCUTS = "Ctrl+L limpiar · Ctrl+C corta la respuesta · Ctrl+D salir"


def cited(answer: Answer) -> set[int]:
    """Números de fuente que Claude citó en la respuesta, ej. {1, 3}."""
    found = {int(i) for i in re.findall(r"\[(\d+)\]", answer.text)}
    return {i for i in found if 1 <= i <= len(answer.sources)}


def _answer_view(text: str) -> Group:
    return Group(Text("IA ›", style="bold cyan"), Markdown(text))


def render_answer(console: Console, events: Iterator[Event]) -> Answer | None:
    """Pinta los eventos de ask_stream. Devuelve la respuesta, o None si se cortó con Ctrl+C."""
    status = live = None
    text, answer = "", None

    def stop_spinner():
        nonlocal status
        if status is not None:
            status.stop()
            status = None

    def show(content: str, final: bool = False):
        nonlocal live
        stop_spinner()
        if live is None:
            # "ellipsis" mientras escribe: con "visible" una respuesta más alta que la
            # terminal deja copias en el scrollback. Live.stop() pinta el texto completo.
            live = Live(_answer_view(content), console=console, refresh_per_second=12,
                        vertical_overflow="ellipsis")
            live.start()
        else:
            # Solo el texto final fuerza repintado; el resto lo pinta el hilo a 12 fps
            live.update(_answer_view(content), refresh=final)

    def stop_live():
        nonlocal live
        if live is not None:
            current, live = live, None
            current.stop()

    try:
        try:
            for event in events:
                if isinstance(event, Status):
                    label = STATUS_LABELS.get(event.step, event.step)
                    if status is None:
                        status = console.status(label, spinner="dots")
                        status.start()
                    else:
                        status.update(label)
                elif isinstance(event, TextDelta):
                    text += event.text
                    show(text)
                elif isinstance(event, Done):
                    answer = event.answer
                    show(answer.text, final=True)  # el texto final manda (rechazo, aviso de corte…)
        finally:
            stop_spinner()
            stop_live()
    except KeyboardInterrupt:
        # Puede llegar en cualquier punto, también dentro de los stop() de arriba
        close = getattr(events, "close", None)
        if close:
            close()  # cierra el stream HTTP y no toca el historial
        stop_spinner()
        stop_live()
        console.show_cursor(True)  # por si Live se cortó antes de devolver el cursor
        if answer is not None:
            return answer  # ya llegó Done: el turno está guardado, no es una respuesta cortada
        console.print(Text("(respuesta cortada)", style="dim"))
        return None
    return answer


def render_sources(console: Console, answer: Answer, only: set[int] | None = None,
                   verbose: bool = False) -> None:
    lines: list[Text] = []
    seen: set[str] = set()
    for i, n in enumerate(answer.sources, 1):
        if only is not None and i not in only:
            continue
        meta = n.node.metadata
        src = meta.get("source", "?")
        page = f" p.{meta['page']}" if "page" in meta else ""
        hp = meta.get("header_path", "/").strip("/")
        line = Text(f"[{i}] ", style="bold")
        line.append(f"{src}{page}")
        if hp:
            line.append(f" › {hp}", style="dim")
        line.append(f"  ({n.score or 0:.2f})", style="dim")
        lines.append(line)
        if src.endswith(".md") and src not in seen:
            seen.add(src)
            url = obsidian_link(src)
            lines.append(Text.from_markup(f"    [link={url}]↗ abrir en Obsidian[/link]", style="cyan"))
            if verbose:
                lines.append(Text(f"    {url}", style="dim"))
        if verbose:
            snippet = n.node.get_content().replace("\n", " ")[:220]
            lines.append(Text(f"    “{snippet}…”", style="italic"))
    if lines:
        console.print(Panel(Group(*lines), title="Fuentes", title_align="left", border_style="blue"))


def render_consulted_hint(console: Console, answer: Answer, used: set[int]) -> None:
    if answer.sources and len(used) < len(answer.sources):
        console.print(Text(f"({len(answer.sources)} fragmentos consultados · /fuentes para verlos todos)",
                           style="dim"))


def render_fragment(console: Console, answer: Answer, n: str) -> None:
    if not n.isdigit() or not 1 <= int(n) <= len(answer.sources):
        console.print(Text(f"Usa /fuentes N con N entre 1 y {len(answer.sources)}."))
        return
    node = answer.sources[int(n) - 1]
    # Text, no str: un nombre con corchetes se interpretaría como markup de rich
    title = Text(f"[{n}] {node.node.metadata.get('source', '?')}  ({node.score or 0:.2f})")
    console.print(Panel(Markdown(node.node.get_content()), title=title, title_align="left",
                        border_style="blue"))


def render_notes(console: Console, notes: dict[str, int]) -> None:
    if not notes:
        console.print("No hay notas indexadas. Ejecuta: python ingest.py")
        return
    out = Text(f"{len(notes)} notas indexadas ({sum(notes.values())} fragmentos)\n", style="bold")
    folder = None
    for src, chunks in notes.items():
        parent, _, name = src.rpartition("/")
        if parent != folder:
            folder = parent
            out.append(f"\n  {parent or '(raíz)'}/\n", style="cyan")
        out.append(f"    {name}  ")
        out.append(f"({chunks})\n", style="dim")
    console.print(out)


def render_welcome(console: Console, vault_name: str, notes: dict[str, int], model: str) -> None:
    body = Text()
    body.append("Chat con tus notas", style="bold")
    body.append(f" · bóveda '{vault_name}'\n")
    if notes:
        body.append(f"{len(notes)} notas · {sum(notes.values())} fragmentos · modelo {model}\n", style="dim")
    else:
        body.append("Índice vacío: ejecuta python ingest.py\n", style="yellow")
    body.append("Escribe tu pregunta · /ayuda para ver los comandos", style="dim")
    console.print(Panel(body, border_style="cyan", expand=False))


def render_error(console: Console, message: str) -> None:
    console.print(Panel(Text(message), border_style="red", title="Error", title_align="left"))


def render_help(console: Console) -> None:
    out = Text("Comandos:\n", style="bold")
    for cmd, desc in HELP_LINES:
        out.append(f"  {cmd:<12}", style="cyan")
        out.append(f"{desc}\n")
    out.append(f"\n{SHORTCUTS}\n", style="dim")
    out.append("Cualquier otro texto es una pregunta sobre tus notas.", style="dim")
    console.print(out)
