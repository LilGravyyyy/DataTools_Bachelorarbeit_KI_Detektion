"""
Zentrale Pfad-Definitionen fuer das gesamte Projekt.

Alle Module importieren ihre Verzeichnispfade aus diesem Modul,
damit Pfade nur an einer Stelle definiert und geaendert werden muessen.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
DATA_DIR = PROJECT_ROOT / "data"

SENSITIVES_DIR = DATA_DIR / "sensitives"

KEY_PATH = SENSITIVES_DIR / "keys.json"

# Stage-Verzeichnisse der Daten-Pipeline
STAGE0_DIR = DATA_DIR / "stage0_raw"
STAGE1_DIR = DATA_DIR / "stage1_protocols_min"
STAGE2_DIR = DATA_DIR / "stage2_speeches_parsed"
STAGE3_DIR = DATA_DIR / "stage3_speeches_master"
STAGE4_DIR = DATA_DIR / "stage4_detector_scores"

STAGE_EXTRA_DIRS: dict[int, Path] = {
    0: STAGE0_DIR / "extra",
    1: STAGE1_DIR / "extra",
    2: STAGE2_DIR / "extra",
    3: STAGE3_DIR / "extra",
    4: STAGE4_DIR / "extra",
}

# Alle Verzeichnisse beim Import automatisch anlegen (exist_ok=True: kein Fehler wenn schon vorhanden)
for _dir in [SENSITIVES_DIR, STAGE0_DIR, STAGE1_DIR, STAGE2_DIR, STAGE3_DIR, STAGE4_DIR,
             *STAGE_EXTRA_DIRS.values()]:
    _dir.mkdir(parents=True, exist_ok=True)