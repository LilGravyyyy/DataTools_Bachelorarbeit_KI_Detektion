"""
Ein-/Ausgabe-Hilfsfunktionen fuer JSON und NDJSON (JSON Lines).

Stellt sicher, dass Elternverzeichnisse automatisch angelegt werden
und alle Dateien in UTF-8 geschrieben werden.
"""

import json
from pathlib import Path
from typing import Iterator, Any


def ensure_parent_dir(path: str | Path) -> None:
    """Legt das Elternverzeichnis von ``path`` an, falls es nicht existiert."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    """
    Liest eine NDJSON-Datei (eine JSON-Zeile pro Record) und gibt
    die Records als Generator zurueck. Leere Zeilen werden uebersprungen.
    """
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def write_jsonl(records, path: str | Path) -> None:
    """
    Schreibt einen Iterator/eine Liste von Dicts als NDJSON-Datei.
    Jeder Record wird als eigene JSON-Zeile geschrieben.
    """
    ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False))
            f.write("\n")


def write_json(obj, path: str | Path) -> None:
    """Schreibt ein einzelnes Objekt als formatierte JSON-Datei (indent=2)."""
    ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
