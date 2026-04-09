#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Haupteinstiegspunkt fuer die gesamte Pipeline.

Fuehrt alle Stages interaktiv durch — jeder Schritt kann
per yes/no uebersprungen oder ausgefuehrt werden.

Usage:
    python main.py
"""

import subprocess
import sys
import time
from pathlib import Path

from collector.stage0_fetch_protocols import DEFAULT_START, DEFAULT_END, collect

PROJECT_ROOT = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Hilfsfunktionen
# ---------------------------------------------------------------------------

def ask_yes_no(prompt: str) -> bool:
    """Fragt den User nach yes/no und gibt True bei 'yes' zurueck."""
    while True:
        answer = input(f"\n{prompt} [y/n]: ").strip().lower()
        if answer in ("y", "yes", "j", "ja"):
            return True
        if answer in ("n", "no", "nein"):
            return False
        print("  Bitte 'y' oder 'n' eingeben.")


def ask_input(prompt: str, default: str) -> str:
    """Fragt den User nach einem Wert mit Default."""
    answer = input(f"  {prompt} [{default}]: ").strip()
    return answer if answer else default


def print_header(step_num: int, total: int, title: str):
    """Gibt einen formatierten Step-Header aus."""
    print(f"\n{'=' * 70}")
    print(f"  Step {step_num}/{total}: {title}")
    print(f"{'=' * 70}")


def run_command(cmd: list[str], description: str) -> bool:
    """Fuehrt einen Befehl aus und gibt Erfolg/Misserfolg zurueck."""
    print(f"\n  Starte: {description}")
    print(f"  Befehl: {' '.join(cmd)}\n")

    start = time.time()
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    elapsed = time.time() - start

    if result.returncode == 0:
        print(f"\n  OK ({elapsed:.1f}s)")
        return True
    else:
        print(f"\n  FEHLER (exit code {result.returncode}, {elapsed:.1f}s)")
        return False


def detect_device() -> str:
    """Prueft ob CUDA verfuegbar ist."""
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            print(f"  GPU erkannt: {name}")
            return "cuda"
    except ImportError:
        pass
    print("  Keine GPU erkannt — verwende CPU")
    return "cpu"


# ---------------------------------------------------------------------------
# Pipeline-Steps
# ---------------------------------------------------------------------------

STEPS = [
    {
        "num": 1,
        "title": "Daten sammeln (Collector)",
        "description": (
            "Laedt Plenarprotokolle des Deutschen Bundestags ueber die DIP-API\n"
            "  herunter und speichert sie als NDJSON-Dateien.\n"
            "  → Output: data/stage0_raw/"
        ),
        "key": "collector",
    },
    {
        "num": 2,
        "title": "Protokolle minimieren",
        "description": (
            "Reduziert die Rohprotokolle auf die relevanten Felder:\n"
            "  protokoll_id, dokumentnummer, datum, text.\n"
            "  → Input:  data/stage0_raw/\n"
            "  → Output: data/stage1_protocols_min/"
        ),
        "key": "stage1",
    },
    {
        "num": 3,
        "title": "Reden extrahieren",
        "description": (
            "Parst die minimierten Protokolle und extrahiert einzelne Reden\n"
            "  anhand von Sprecher-Headern und Rede-Text-Heuristiken.\n"
            "  → Input:  data/stage1_protocols_min/\n"
            "  → Output: data/stage2_speeches_parsed/"
        ),
        "key": "stage2",
    },
    {
        "num": 4,
        "title": "Reden bereinigen & validieren",
        "description": (
            "Bereinigt Reden (Whitespace, Unicode), extrahiert Sprecher-Infos\n"
            "  und Zwischenrufe, filtert zu kurze Reden (< 80 Woerter).\n"
            "  → Input:  data/stage2_speeches_parsed/\n"
            "  → Output: data/stage3_speeches_master/"
        ),
        "key": "stage3",
    },
    {
        "num": 5,
        "title": "Detektoren anwenden",
        "description": (
            "Wendet alle 4 KI-Text-Detektormethoden auf die bereinigten Reden an:\n"
            "  GLTR, Binoculars, RoBERTa, Intrinsic Dimension.\n"
            "  Checkpoint/Resume-faehig.\n"
            "  → Input:  data/stage3_speeches_master/\n"
            "  → Output: data/stage4_detector_scores/detector_scores.ndjson"
        ),
        "key": "detector",
    },
]


def run_collector() -> bool:
    """Step 1: Daten ueber die DIP-API sammeln."""
    print("  Datumsformat: YYYY-MM-DD  (Beispiel: 2018-01-01 fuer 1. Januar 2018)")
    start = ask_input("Startdatum (YYYY-MM-DD)", DEFAULT_START)
    end = ask_input("Enddatum   (YYYY-MM-DD)", DEFAULT_END)

    print(f"\n  Starte: Collector: {start} bis {end}\n")
    try:
        collect(start, end)
        return True
    except Exception as e:
        print(f"\n  FEHLER: {e}")
        return False


def run_stage1() -> bool:
    """Step 2: Rohprotokolle minimieren."""
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "cleaner" / "stage1_protocols_min.py"),
    ]
    return run_command(cmd, "Step 2: Protokolle minimieren")


def run_stage2() -> bool:
    """Step 3: Reden aus Protokollen extrahieren."""
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "cleaner" / "stage2_parse_speeches.py"),
    ]
    return run_command(cmd, "Step 3: Reden extrahieren")


def run_stage3() -> bool:
    """Step 4: Reden bereinigen und validieren."""
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "cleaner" / "stage3_clean_validate.py"),
    ]
    return run_command(cmd, "Step 4: Reden bereinigen & validieren")


def run_detector() -> bool:
    """Step 5: Alle 4 Detektoren auf die Reden anwenden."""
    device = detect_device()
    cmd = [
        sys.executable, "-m", "detector.stage4_detector_scores_pipeline",
        "--device", device,
    ]
    return run_command(cmd, f"Step 5: Detektoren ({device})")


# Mapping: step key -> runner function
RUNNERS = {
    "collector": run_collector,
    "stage1": run_stage1,
    "stage2": run_stage2,
    "stage3": run_stage3,
    "detector": run_detector,
}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("  DataTools — Gesamte Pipeline")
    print("  KI-Text-Erkennung in Bundestagsreden")
    print(f"  Projektverzeichnis: {PROJECT_ROOT}")
    print(f"  Python: {sys.executable}")
    print("=" * 70)

    total = len(STEPS)
    results = []

    for step in STEPS:
        print_header(step["num"], total, step["title"])
        print(f"\n  {step['description']}\n")

        if not ask_yes_no(f"  Step {step['num']} ausfuehren?"):
            print("  → Uebersprungen.")
            results.append((step["title"], None))
            continue

        runner = RUNNERS[step["key"]]
        ok = runner()
        results.append((step["title"], ok))

        if not ok:
            if not ask_yes_no("  Step fehlgeschlagen. Trotzdem weitermachen?"):
                print("\n  Pipeline abgebrochen.")
                break

    # --- Zusammenfassung ---
    print(f"\n{'=' * 70}")
    print("  ZUSAMMENFASSUNG")
    print(f"{'=' * 70}")
    for title, ok in results:
        if ok is None:
            status = "SKIP"
        elif ok:
            status = "OK"
        else:
            status = "FEHLER"
        print(f"  [{status:>6}]  {title}")

    failed = sum(1 for _, ok in results if ok is False)
    skipped = sum(1 for _, ok in results if ok is None)
    success = sum(1 for _, ok in results if ok is True)

    print(f"\n  {success} erfolgreich, {skipped} uebersprungen, {failed} fehlgeschlagen.")
    print("=" * 70)


if __name__ == "__main__":
    main()
