"""
Binoculars-Methode (Hans et al., 2024 — "Spotting LLMs With Binoculars").

Kernidee: Zwei LLMs (Observer = Basis, Performer = Instruct) analysieren
denselben Text. KI-Text liegt typischerweise in der Hochwahrscheinlichkeits-
region beider Modelle UND die Verteilungen der Modelle stimmen dort ueberein.
Menschlicher Text hingegen ist fuer das Performer-Modell "ueberraschender",
als es das Observer-Modell erwarten wuerde — das Verhaeltnis PPL/CE trennt beide.

Score-Formel:
    B(x) = PPL_performer(x) / CE(p_observer || p_performer)(x)

Interpretation:
    niedriger Score  ->  KI-verdaechtig
    hoher Score      ->  menschlich-verdaechtig

Ausgabe: 3 Scores pro Rede (bino_score, bino_chunk_count, bino_token_count).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

from helper.chunking import make_chunks

# Qwen2.5-1.5B: Apache-2.0-lizenziert, kein gated access, kein HF-Login nötig.
# Explizit multilinguals Modell mit dokumentiertem Deutsch-Support.
# Base- und Instruct-Variante teilen denselben Tokenizer →
# Voraussetzung für Binoculars (identische Tokenisierung beider Modelle).
OBSERVER_MODEL  = "Qwen/Qwen2.5-1.5B"
PERFORMER_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


@dataclass
class BinoConfig:
    chunk_tokens:       int = 512
    overlap_tokens:     int = 50
    min_tokens_per_chunk: int = 50
    device: str | None = None      # None => auto
    dtype:  str = "float32"        # "float16" nur auf CUDA-GPU


@dataclass
class BinoModel:
    """Hält Tokenizer, Observer- und Performer-Modell – einmalig geladen, mehrfach verwendbar."""
    tokenizer: Any
    observer:  Any
    performer: Any
    device:    torch.device


def _device(cfg: BinoConfig) -> torch.device:
    """Bestimmt das Zielgeraet: explizit aus Config oder auto-detect (CUDA/CPU)."""
    if cfg.device:
        return torch.device(cfg.device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(cfg: BinoConfig) -> BinoModel:
    """Beide Modelle einmalig laden und als BinoModel zurückgeben."""
    device = _device(cfg)

    if cfg.dtype == "float16" and device.type != "cuda":
        raise ValueError("float16 nur auf CUDA sinnvoll.")
    torch_dtype = torch.float16 if cfg.dtype == "float16" else torch.float32

    # Beide Modelle teilen denselben Tokenizer (Qwen2.5-1.5B / 1.5B-Instruct)
    tokenizer = AutoTokenizer.from_pretrained(OBSERVER_MODEL)

    # WICHTIG: kein device_map="auto" – das würde Schichten auf mehrere
    # Devices verteilen und den manuellen Tensor-Transfer sabotieren.
    # Stattdessen: Modell einheitlich auf ein Device laden.
    observer = AutoModelForCausalLM.from_pretrained(OBSERVER_MODEL, torch_dtype=torch_dtype)
    observer.to(device).eval()

    performer = AutoModelForCausalLM.from_pretrained(PERFORMER_MODEL, torch_dtype=torch_dtype)
    performer.to(device).eval()

    return BinoModel(tokenizer=tokenizer, observer=observer, performer=performer, device=device)


@torch.no_grad()
def _score_chunk(chunk_ids: list[int], bino_model: BinoModel) -> float | None:
    """
    Binoculars-Score für einen Chunk.

    Warum nicht einfach log_p_observer − log_p_performer?
    -------------------------------------------------------
    Diese Differenz nutzt nur den Punktwert (log-Wahrscheinlichkeit des tatsächlichen
    Tokens) und ignoriert, ob die Modelle an jeder Position ÄHNLICHE Verteilungen haben.
    Das ist schwach: ein Modell, das bei Token x="die" hohe Wahrscheinlichkeit gibt,
    und ein anderes Modell, das dasselbe tut, können sich trotzdem in ihrer vollen
    Verteilung stark unterscheiden – und genau dieses Verhältnis ist diskriminativ.

    CE(p_observer || p_performer) erfasst, wie sehr das Performer-Modell von dem
    abweicht, was das Observer-Modell erwartet. Bei KI-Text stimmen beide Modelle
    weitgehend überein (kleiner CE-Nenner). Bei menschlichem Text divergieren sie
    mehr, sodass der Nenner größer wird → das Verhältnis PPL/CE sinkt.
    """
    if len(chunk_ids) < 2:
        return None

    input_ids = torch.tensor([chunk_ids], dtype=torch.long, device=bino_model.device)

    # Vorwärtspass durch beide Modelle
    obs_logits  = bino_model.observer(input_ids=input_ids).logits   # [1, seq, vocab]
    perf_logits = bino_model.performer(input_ids=input_ids).logits  # [1, seq, vocab]

    # Shift: Token t wird aus x_{<t} vorhergesagt
    target_ids    = input_ids[:, 1:]            # [1, seq-1]
    obs_logits_s  = obs_logits[:, :-1, :]       # [1, seq-1, vocab]
    perf_logits_s = perf_logits[:, :-1, :]      # [1, seq-1, vocab]

    # Sicherheitscheck: Token-IDs müssen im gültigen Bereich liegen,
    # sonst löst cross_entropy einen CUDA device-side assert aus.
    vocab_size = perf_logits_s.size(-1)
    if target_ids.max().item() >= vocab_size or target_ids.min().item() < 0:
        return None

    # float32 für numerische Stabilität bei softmax (float16-Logits können überfluten)
    obs_logits_s  = obs_logits_s.float()
    perf_logits_s = perf_logits_s.float()

    # --- PPL_performer -------------------------------------------------------
    # Standard-Cross-Entropy-Loss: mittleres -log p_performer(x_t | x_{<t})
    ppl_performer = F.cross_entropy(
        perf_logits_s.view(-1, perf_logits_s.size(-1)),
        target_ids.view(-1),
    ).item()

    # --- CE(p_observer || p_performer) ---------------------------------------
    # Volle Verteilung des Observers an jeder Position:
    obs_probs  = F.softmax(obs_logits_s, dim=-1)       # [1, seq-1, vocab]
    # Log-Wahrscheinlichkeit des Performers über das gesamte Vokabular:
    perf_logps = F.log_softmax(perf_logits_s, dim=-1)  # [1, seq-1, vocab]
    # Kreuzentropie: -Σ_v p_o(v) * log p_p(v), gemittelt über Positionen
    ce_cross = -(obs_probs * perf_logps).sum(dim=-1).mean().item()

    if ce_cross <= 0 or not np.isfinite(ce_cross) or not np.isfinite(ppl_performer):
        return None

    return ppl_performer / ce_cross


def run_binoculars(text: str, bino_model: BinoModel,
                   cfg: BinoConfig | None = None) -> dict[str, Any]:
    """
    Berechnet den Binoculars-Score für einen Text.
    bino_model muss vorab per load_model() erstellt werden (einmalig pro Lauf).

    Rückgabe:
        bino_score:       Median der Chunk-Scores (None wenn kein Chunk auswertbar)
        bino_chunk_count: Anzahl ausgewerteter Chunks
        bino_token_count: Gesamtzahl der Tokens
    """
    cfg = cfg or BinoConfig()

    token_ids = bino_model.tokenizer.encode(text)
    chunks = make_chunks(token_ids, cfg.chunk_tokens, cfg.overlap_tokens, cfg.min_tokens_per_chunk)

    if not chunks:
        return {"bino_score": None, "bino_chunk_count": 0, "bino_token_count": len(token_ids)}

    scores = []
    for ch in chunks:
        s = _score_chunk(ch, bino_model)
        if s is not None:
            scores.append(s)

    return {
        "bino_score":       float(np.median(scores)) if scores else None,
        "bino_chunk_count": len(scores),
        "bino_token_count": len(token_ids),
    }
