"""Alimenta (o actualiza) la base de conocimiento con tu bóveda.

Uso:
    python ingest.py                 # incremental: solo lo nuevo o modificado
    python ingest.py --rebuild       # borra todo y re-indexa desde cero

La carpeta que se indexa es VAULT_PATH (en .env).
"""
import argparse

import config
from rag.index import sync


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Indexa tu bóveda (VAULT_PATH) en ChromaDB")
    p.add_argument("--rebuild", action="store_true", help="borra el índice y re-indexa")
    return p


def main() -> None:
    args = build_parser().parse_args()
    print(f"Indexando: {config.VAULT_PATH}")
    stats = sync(config.VAULT_PATH, rebuild=args.rebuild)
    print("  ".join(f"{k}: {v}" for k, v in stats.items()))


if __name__ == "__main__":
    main()
