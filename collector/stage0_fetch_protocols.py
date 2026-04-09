"""
DIP-API-Client zum Herunterladen von Plenarprotokollen des Deutschen Bundestags.

Nutzt die oeffentliche DIP-API (Dokumentations- und Informationssystem fuer
Parlamentsmaterialien) und speichert die Ergebnisse als NDJSON-Dateien.

Voraussetzung:
    API-Key in data/sensitives/keys.json: {"bip-api-key": "DEIN_KEY"}

Aufruf:
    Wird ueber main.py gestartet (Step 1: Collector).
"""

import json
from datetime import datetime
from functools import lru_cache

import requests

from helper.paths import KEY_PATH, STAGE0_DIR

PLENAR_URL = "https://search.dip.bundestag.de/api/v1/plenarprotokoll-text"

DEFAULT_START = "2018-01-01"
DEFAULT_END = "2026-12-31"

@lru_cache(maxsize=1)
def _load_headers():
    """Laedt den API-Key aus keys.json und gibt die Auth-Header zurueck (gecacht)."""
    try:
        with KEY_PATH.open("r", encoding="utf-8") as f:
            key = json.load(f).get("bip-api-key")
    except FileNotFoundError:
        raise FileNotFoundError(f"keys.json nicht gefunden: {KEY_PATH}")

    if not key:
        raise ValueError("API-Key fehlt in keys.json")

    return {"Authorization": "ApiKey " + key}

def build_params(start, end, cursor=""):
    """Erstellt die Query-Parameter fuer die DIP-API-Anfrage."""
    params = {
        "f.datum.start": start,
        "f.datum.end": end,
        "f.zuordnung": "BT"
    }
    if cursor:
        params["cursor"] = cursor
    return params

def fetch_all_plenar(start, end):
    """Ruft ALLE Plenarprotokolle ab, paginiert ueber cursor."""
    headers = _load_headers()
    all_docs = []
    num_found = 0
    cursor = ""
    page = 1

    while True:
        params = build_params(start, end, cursor)
        response = requests.get(PLENAR_URL, params=params, headers=headers, timeout=10)
        response.raise_for_status()
        data = response.json()

        docs = data.get("documents", [])
        num_found = data.get("numFound", 0)

        print(f"[GET] Seite {page}: {len(docs)} Dokumente (gesamt: {num_found})")

        all_docs.extend(docs)

        cursor = data.get("cursor", "")
        if not cursor or not docs:
            break
        page += 1

    print(f"[GET] Geladen: {len(all_docs)} von {num_found}")
    return all_docs

def make_run_id() -> str:
    """Erzeugt eine eindeutige Lauf-ID basierend auf dem aktuellen Zeitstempel."""
    return datetime.now().strftime("%Y-%m-%d-T%H-%M")


def save_data_ndjson(docs, start, end):
    """Speichert eine Liste von Dokumenten als NDJSON-Datei in data/stage0_raw/."""
    out_path = STAGE0_DIR / f"ID{make_run_id()}___S{start}_E{end}.ndjson"

    with out_path.open("w", encoding="utf-8") as f:
        for doc in docs:
            line = json.dumps(doc, ensure_ascii=False)
            f.write(line + "\n")

    print(f"[SAVE] {len(docs)} Dokumente -> {out_path.name}")

def collect(start_str: str, end_str: str):
    """Laedt Plenarprotokolle jahresweise herunter und speichert sie."""
    start = datetime.strptime(start_str, "%Y-%m-%d").date()
    end = datetime.strptime(end_str, "%Y-%m-%d").date()

    # Jahresweise Abfrage: DIP-API paginiert bei zu vielen Ergebnissen,
    # daher wird der Zeitraum in einzelne Kalenderjahre aufgeteilt.
    for year in range(start.year, end.year + 1):
        print(f"--- Jahr {year} ---")

        # Auf den tatsaechlich angefragten Bereich innerhalb des Jahres klemmen
        start_date = max(start, datetime(year, 1, 1).date())
        end_date = min(end, datetime(year, 12, 31).date())

        docs = fetch_all_plenar(start_date.isoformat(), end_date.isoformat())
        save_data_ndjson(docs, start_date.isoformat(), end_date.isoformat())

    print("[GET] Status: OK")
    print("[GET] Fertig")