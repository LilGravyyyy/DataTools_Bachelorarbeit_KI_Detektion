"""
Stage 4: Batch-Pipeline — alle 4 Detektormethoden auf gefilterte Reden anwenden.

Robustheit:
  - Checkpoint/Resume: Output-NDJSON ist Append-only, verarbeitete IDs werden
    beim Neustart gelesen und uebersprungen.
  - Per-Speech try/except: Ein Fehler in einer Methode killt nicht den Lauf.
  - Logging: Console (INFO) + Datei (DEBUG)

Aufruf:
  python -m detector.stage4_detector_scores_pipeline                          # Voller Lauf (A6000)
  python -m detector.stage4_detector_scores_pipeline                          # Resume nach Crash
  python -m detector.stage4_detector_scores_pipeline --limit 5 --device cpu   # Debug lokal
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from helper import paths
from helper.io import read_jsonl, write_json


# ---------------------------------------------------------------------------
# Dataclass: alle Modelle gebündelt
# ---------------------------------------------------------------------------

@dataclass
class AllModels:
    """Alle 4 Detektormodelle, einmalig geladen."""
    gltr_model: Any
    gltr_cfg: Any
    bino_model: Any
    bino_cfg: Any
    roberta_model: Any
    roberta_cfg: Any
    ide_model: Any
    ide_cfg: Any


# ---------------------------------------------------------------------------
# Model Loading
# ---------------------------------------------------------------------------

def load_all_models(device: str = "cuda", dtype: str = "float16") -> AllModels:
    """Alle Modelle einmalig laden. Binoculars zuerst (groeßtes → fail-fast)."""
    log = logging.getLogger("pipeline")

    # 1) Binoculars – 2x Qwen2.5-1.5B (~6 GB float32 / ~3 GB float16)
    log.info("Lade Binoculars (2x Qwen2.5-1.5B) ...")
    from detector.methods.binoculars import load_model as load_bino, BinoConfig
    bino_cfg = BinoConfig(chunk_tokens=512, overlap_tokens=50,
                          device=device, dtype=dtype)
    bino_model = load_bino(bino_cfg)

    # 2) GLTR – German GPT-2 (~500 MB)
    # WICHTIG: Immer float32 – German GPT-2 in float16 erzeugt NaN/Inf in
    # cross_entropy, was zu CUDA device-side asserts führt. Das Modell ist
    # klein genug (~500 MB float32), sodass kein Speicherproblem entsteht.
    log.info("Lade GLTR (German GPT-2, float32) ...")
    from detector.methods.ppl_gltr import load_model as load_gltr, GLTRConfig
    gltr_cfg = GLTRConfig(chunk_tokens=512, overlap_tokens=50,
                          device=device, dtype="float32")
    gltr_model = load_gltr(gltr_cfg)

    # 3) RoBERTa Detector (~500 MB)
    log.info("Lade RoBERTa Detector ...")
    from detector.methods.roberta_detector import (
        load_model as load_rob, RobertaDetConfig,
    )
    rob_cfg = RobertaDetConfig(max_length=512, stride=128, aggregation="mean",
                               device=device, dtype=dtype)
    rob_model = load_rob(rob_cfg)

    # 4) IDE – XLM-RoBERTa (~1.1 GB)  (PHD nach Tulchinskii et al., 2023)
    log.info("Lade IDE (XLM-RoBERTa fuer PHD) ...")
    from detector.methods.intrinsic_dimension import (
        load_model as load_ide, IDEConfig,
    )
    ide_cfg = IDEConfig(min_tokens=80, device=device)
    ide_model = load_ide(ide_cfg)

    log.info("Alle Modelle erfolgreich geladen.")
    return AllModels(
        gltr_model=gltr_model,   gltr_cfg=gltr_cfg,
        bino_model=bino_model,   bino_cfg=bino_cfg,
        roberta_model=rob_model, roberta_cfg=rob_cfg,
        ide_model=ide_model,     ide_cfg=ide_cfg,
    )


# ---------------------------------------------------------------------------
# Checkpoint / Resume
# ---------------------------------------------------------------------------

def _sanitize_output_file(path: Path) -> int:
    """
    Stellt sicher, dass die Output-Datei nur valide JSON-Zeilen enthält.
    Entfernt ggf. eine abgebrochene letzte Zeile nach einem Crash.
    Gibt die Anzahl valider Zeilen zurück.
    """
    if not path.exists():
        return 0

    valid_lines: list[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                json.loads(line)
                valid_lines.append(line)
            except json.JSONDecodeError:
                pass  # korrupte Zeile verwerfen

    with open(path, "w", encoding="utf-8") as f:
        for line in valid_lines:
            f.write(line + "\n")

    return len(valid_lines)


def _load_done_ids(path: Path) -> set[str]:
    """Liest bereits verarbeitete speech_ids aus der Output-Datei."""
    done: set[str] = set()
    if not path.exists():
        return done
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                sid = rec.get("speech_id")
                if sid:
                    done.add(sid)
            except json.JSONDecodeError:
                pass
    return done


# ---------------------------------------------------------------------------
# GPU-Hilfsfunktion
# ---------------------------------------------------------------------------

def _maybe_clear_gpu():
    """Leert den CUDA-Cache, falls eine GPU verfuegbar ist."""
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except RuntimeError:
            # CUDA-Kontext ist bereits kaputt – nichts mehr zu tun
            pass


# ---------------------------------------------------------------------------
# Null-Ergebnis-Templates (fuer Fehlerfall: Schema bleibt konsistent)
# ---------------------------------------------------------------------------

_GLTR_NULLS = {
    "ppl_median": None, "token_count": None, "chunk_count": None,
    "gltr_top10_frac": None, "gltr_top100_frac": None,
    "gltr_top1000_frac": None, "gltr_rest_frac": None, "gltr_tokens_used": None,
}
_BINO_NULLS = {
    "bino_score": None, "bino_chunk_count": None, "bino_token_count": None,
}
_ROBERTA_NULLS = {
    "roberta_score": None, "roberta_chunk_count": None, "roberta_token_count": None,
}
_IDE_NULLS = {
    "id_score": None, "id_token_count": None, "id_skipped": None,
}

# ---------------------------------------------------------------------------
# Per-Speech Verarbeitung
# ---------------------------------------------------------------------------

def process_one_speech(speech: dict, models: AllModels,
                       log: logging.Logger) -> dict[str, Any]:
    """Verarbeitet eine Rede mit allen 4 Methoden. Wirft nie eine Exception."""

    speech_id = speech["speech_id"]
    text_clean_flat = speech["text_clean_flat"]

    result: dict[str, Any] = {
        "speech_id": speech_id,
        "datum": speech.get("datum"),
        "word_count": speech.get("word_count"),
        "sentence_count": speech.get("sentence_count"),
        "errors": [],
    }

    # Hilfsfunktion: GPU-Fehler sofort sichtbar machen (CUDA ist asynchron!)
    def _sync_gpu():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def _is_cuda_fatal(exc: Exception) -> bool:
        """Prüft ob der Fehler den CUDA-Kontext dauerhaft zerstört hat."""
        msg = str(exc).lower()
        return "device-side assert" in msg or "cuda error" in msg

    # --- 1) GLTR ---
    try:
        from detector.methods.ppl_gltr import run_gltr
        result.update(run_gltr(text_clean_flat,
                               models.gltr_model, models.gltr_cfg))
        _sync_gpu()
    except Exception as e:
        log.error("[%s] GLTR fehlgeschlagen: %s", speech_id, e)
        result["errors"].append(f"gltr: {e}")
        result.update(_GLTR_NULLS)
        if _is_cuda_fatal(e):
            raise RuntimeError(f"CUDA fatal in GLTR: {e}") from e

    # --- 2) Binoculars ---
    try:
        from detector.methods.binoculars import run_binoculars
        result.update(run_binoculars(text_clean_flat,
                                     models.bino_model, models.bino_cfg))
        _sync_gpu()
    except Exception as e:
        log.error("[%s] Binoculars fehlgeschlagen: %s", speech_id, e)
        result["errors"].append(f"binoculars: {e}")
        result.update(_BINO_NULLS)
        if _is_cuda_fatal(e):
            raise RuntimeError(f"CUDA fatal in Binoculars: {e}") from e

    # --- 3) RoBERTa ---
    try:
        from detector.methods.roberta_detector import run_roberta
        result.update(run_roberta(text_clean_flat,
                                  models.roberta_model, models.roberta_cfg))
        _sync_gpu()
    except Exception as e:
        log.error("[%s] RoBERTa fehlgeschlagen: %s", speech_id, e)
        result["errors"].append(f"roberta: {e}")
        result.update(_ROBERTA_NULLS)
        if _is_cuda_fatal(e):
            raise RuntimeError(f"CUDA fatal in RoBERTa: {e}") from e

    # --- 4) IDE ---
    try:
        from detector.methods.intrinsic_dimension import run_ide
        result.update(run_ide(text_clean_flat, models.ide_model, models.ide_cfg))
        _sync_gpu()
    except Exception as e:
        log.error("[%s] IDE fehlgeschlagen: %s", speech_id, e)
        result["errors"].append(f"ide: {e}")
        result.update(_IDE_NULLS)
        if _is_cuda_fatal(e):
            raise RuntimeError(f"CUDA fatal in IDE: {e}") from e

    # errors aufräumen
    if not result["errors"]:
        result["errors"] = None

    return result


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def _setup_logging(log_file: Path) -> logging.Logger:
    """Konfiguriert Logging: DEBUG-Level in Datei, INFO-Level auf Console."""
    log_file.parent.mkdir(parents=True, exist_ok=True)

    log = logging.getLogger("pipeline")
    log.setLevel(logging.DEBUG)

    # Datei: DEBUG
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(
        "%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    ))
    log.addHandler(fh)

    # Console: INFO
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("%(levelname)-8s  %(message)s"))
    log.addHandler(ch)

    return log


# ---------------------------------------------------------------------------
# Hauptschleife
# ---------------------------------------------------------------------------

def run_pipeline(args: argparse.Namespace) -> None:
    """Hauptschleife: Laedt Modelle, verarbeitet Reden mit Checkpoint/Resume, speichert Ergebnisse."""
    # --- Pfade ---
    input_dir = Path(args.input)
    output_path = Path(args.output) if args.output else paths.STAGE4_DIR / "detector_scores.ndjson"
    extra_dir = output_path.parent / "extra"
    log_path = extra_dir / "detector_scores.log"

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # --- Logging ---
    log = _setup_logging(log_path)
    log.info("=" * 60)
    log.info("Pipeline gestartet: %s", datetime.now().isoformat())
    log.info("Input:  %s", input_dir)
    log.info("Output: %s", output_path)
    log.info("Device: %s, dtype: %s", args.device, args.dtype)

    # --- Input laden + filtern ---
    log.info("Lade Stage-3-Reden ...")
    speeches: list[dict] = []
    input_files = sorted(input_dir.glob(args.pattern))
    for f in input_files:
        for rec in read_jsonl(f):
            if rec.get("dropped", False):
                continue
            speeches.append(rec)
            if args.limit and len(speeches) >= args.limit:
                break
        if args.limit and len(speeches) >= args.limit:
            break

    log.info("Geladen: %d Reden (aus %d Dateien, Filter: not dropped)",
             len(speeches), len(input_files))

    # --- Checkpoint ---
    valid_count = _sanitize_output_file(output_path)
    done_ids = _load_done_ids(output_path)
    todo = [s for s in speeches if s["speech_id"] not in done_ids]

    log.info("Checkpoint: %d bereits verarbeitet, %d verbleibend", len(done_ids), len(todo))

    if not todo:
        log.info("Nichts zu tun – alle Reden bereits verarbeitet.")
        return

    # --- Modelle laden ---
    models = load_all_models(device=args.device, dtype=args.dtype)

    # --- Verarbeitung ---
    t_start = time.time()
    errors_total = 0

    _ALL_NULLS = {**_GLTR_NULLS, **_BINO_NULLS, **_ROBERTA_NULLS, **_IDE_NULLS}

    with open(output_path, "a", encoding="utf-8") as fout:
        for i, speech in enumerate(tqdm(todo, desc="Scoring", unit="rede")):
            t0 = time.time()
            cuda_crashed = False

            try:
                result = process_one_speech(speech, models, log)
            except RuntimeError as e:
                if "CUDA" in str(e) or "device-side assert" in str(e):
                    log.error("[%s] CUDA-Fehler: %s — Rede wird übersprungen",
                              speech["speech_id"], e)
                    # Rede mit Null-Werten speichern
                    result = {
                        "speech_id": speech["speech_id"],
                        "datum": speech.get("datum"),
                        "word_count": speech.get("word_count"),
                        "sentence_count": speech.get("sentence_count"),
                        "errors": [f"cuda_crash: {e}"],
                        **_ALL_NULLS,
                    }
                    cuda_crashed = True
                else:
                    raise

            fout.write(json.dumps(result, ensure_ascii=False) + "\n")
            fout.flush()

            # Nach CUDA-Crash: Rede ist gespeichert (mit Nulls), Pipeline stoppt.
            # Beim Neustart wird diese Rede per Checkpoint übersprungen.
            if cuda_crashed:
                log.critical("GPU-Kontext ist nach CUDA-Assert dauerhaft kaputt. "
                             "Pipeline stoppt. Neustart überspringt die fehlerhafte "
                             "Rede automatisch (Checkpoint).")
                break

            dt = time.time() - t0
            log.debug("[%s] fertig in %.2fs", speech["speech_id"], dt)

            if result.get("errors"):
                errors_total += 1

            if (i + 1) % args.gpu_clear_interval == 0:
                _maybe_clear_gpu()
                log.debug("CUDA-Cache geleert nach %d Reden", i + 1)

    # --- Zusammenfassung ---
    elapsed = time.time() - t_start
    total_done = len(done_ids) + len(todo)
    speed = len(todo) / elapsed if elapsed > 0 else 0

    log.info("Pipeline beendet: %s", datetime.now().isoformat())
    log.info("Verarbeitet: %d Reden in %.1fs (%.2f Reden/s)", len(todo), elapsed, speed)
    log.info("Gesamt im Output: %d, Fehler: %d", total_done, errors_total)

    # --- Stats + Manifest ---
    stats = {
        "speeches_total": len(speeches),
        "speeches_processed_this_run": len(todo),
        "speeches_resumed_from_checkpoint": len(done_ids),
        "errors_total": errors_total,
        "elapsed_seconds": round(elapsed, 1),
        "speeches_per_second": round(speed, 3),
    }
    write_json(stats, extra_dir / "detector_scores.stats.json")

    manifest = {
        "stage": "stage4_detector_scores",
        "run_timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "input": str(input_dir.resolve()),
        "output": str(output_path.resolve()),
        "parameters": {
            "device": args.device,
            "dtype": args.dtype,
            "limit": args.limit,
            "gpu_clear_interval": args.gpu_clear_interval,
            "methods": ["gltr", "binoculars", "roberta", "ide"],
        },
        "stats": stats,
    }
    write_json(manifest, extra_dir / "detector_scores.manifest.json")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    """CLI-Einstiegspunkt: Parst Argumente und startet die Pipeline."""
    parser = argparse.ArgumentParser(
        description="Stage 4: Alle 4 AI-Text-Detektormethoden auf gefilterte Reden anwenden.",
    )
    parser.add_argument("--input", default=str(paths.STAGE3_DIR),
                        help="Input-Verzeichnis mit Stage-3-NDJSON (default: STAGE3_DIR).")
    parser.add_argument("--output", default=None,
                        help="Output-NDJSON-Pfad (default: STAGE4_DIR/detector_scores.ndjson).")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"],
                        help="Device fuer GPU-Modelle (default: cuda).")
    parser.add_argument("--dtype", default="float16", choices=["float16", "float32"],
                        help="Modell-Praezision (default: float16).")
    parser.add_argument("--limit", type=int, default=None,
                        help="Optional: nur erste N Reden verarbeiten (Debug).")
    parser.add_argument("--gpu-clear-interval", type=int, default=100,
                        help="CUDA-Cache alle N Reden leeren (default: 100).")
    parser.add_argument("--pattern", default="*.ndjson",
                        help="Glob-Pattern fuer Input-Dateien (default: *.ndjson).")
    args = parser.parse_args()

    run_pipeline(args)


if __name__ == "__main__":
    main()
