"""Alimenta (o actualiza) la base de conocimiento con tu bóveda.

Uso:
    python ingest.py                 # incremental: solo lo nuevo o modificado
    python ingest.py --rebuild       # borra todo y re-indexa desde cero
    python ingest.py --path ~/Docs   # indexa otra carpeta
"""
import argparse
from pathlib import Path

import config
from rag.index import sync


def main() -> None:
    p = argparse.ArgumentParser(description="Indexa tus notas en ChromaDB")
    p.add_argument("--path", type=Path, default=config.VAULT_PATH)
    p.add_argument("--rebuild", action="store_true")
    args = p.parse_args()

    print(f"Indexando: {args.path.expanduser().resolve()}")
    stats = sync(args.path.expanduser().resolve(), rebuild=args.rebuild)
    print("  ".join(f"{k}: {v}" for k, v in stats.items()))


if __name__ == "__main__":
    main()
