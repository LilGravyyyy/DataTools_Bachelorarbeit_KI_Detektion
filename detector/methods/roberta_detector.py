"""
RoBERTa-basierter KI-Text-Detektor (reine Inferenz, kein Fine-Tuning).

Modell: Hello-SimpleAI/chatgpt-detector-roberta
Quelle: Guo et al. (2023) — "How Close is ChatGPT to Human Experts?"
Lizenz: MIT

Methodische Limitation:
    Das Modell wurde auf englischsprachigem Text trainiert. Die Anwendung
    auf deutsche Bundestagsreden ist eine bewusste Limitation, die in der
    Auswertung diskutiert wird. Analytische Frage: Zeigt ein sprachlich
    fehlausgerichteter Detektor trotzdem zeitliche Trends?

Output-Score: 0..1 (hoeher = KI-verdaechtiger laut Modell).
Kein Threshold, kein Label — nur kontinuierlicher Score fuer Zeitreihenanalyse.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


@dataclass
class RobertaDetConfig:
    model_name: str = "Hello-SimpleAI/chatgpt-detector-roberta"
    device: str | None = None      # None => auto
    dtype: str = "float32"         # "float16" sinnvoll auf GPU
    max_length: int = 512          # RoBERTa-Limit inkl. [CLS] und [SEP]
    stride: int = 128              # Overlap beim Chunking
    aggregation: str = "mean"      # "mean" oder "median" über Chunks


@dataclass
class RobertaDetModel:
    """Hält Tokenizer und Modell – einmalig geladen, mehrfach verwendbar."""
    tokenizer: Any
    model: Any
    device: torch.device
    ai_idx: int   # Index der KI-Klasse im Logit-Vektor


def _device(cfg: RobertaDetConfig) -> torch.device:
    """Bestimmt das Zielgeraet: explizit aus Config oder auto-detect (CUDA/CPU)."""
    if cfg.device:
        return torch.device(cfg.device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _find_ai_idx(model) -> int:
    """
    Liest den Index der KI-Klasse aus dem Modell-Label-Mapping.
    Sucht nach plausiblen Bezeichnungen ('AI', 'generated', 'ChatGPT', 'fake', …).
    Fallback: Index 1 bei binären Modellen.
    """
    id2label = getattr(model.config, "id2label", {}) or {}
    for idx, lab in id2label.items():
        s = str(lab).lower()
        if any(k in s for k in ["ai", "generated", "machine", "synthetic", "chatgpt", "fake"]):
            return int(idx)
    return 1  # Standard-Fallback für binäre Klassifikatoren


def load_model(cfg: RobertaDetConfig) -> RobertaDetModel:
    """Modell einmalig laden und als RobertaDetModel zurückgeben."""
    device = _device(cfg)

    if cfg.dtype == "float16" and device.type != "cuda":
        raise ValueError("float16 nur auf CUDA sinnvoll.")

    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name,
        torch_dtype=torch.float16 if cfg.dtype == "float16" else None,
    )
    model.to(device).eval()

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    ai_idx = _find_ai_idx(model)

    return RobertaDetModel(tokenizer=tokenizer, model=model, device=device, ai_idx=ai_idx)


def _make_chunks(raw_ids: list[int], max_content: int, stride: int) -> list[list[int]]:
    """
    Sliding-Window-Chunking auf rohe Token-IDs (OHNE Sondertokens).
    max_content = max_length − 2  (Platz für [CLS] und [SEP] pro Chunk).

    Warum ohne Sondertokens chunken?
    ---------------------------------
    Wenn man den vollen Text mit add_special_tokens=True tokenisiert und dann
    in 512er-Fenster schneidet, enthält nur der erste Chunk ein [CLS] am Anfang
    und kein Chunk außer dem ersten endet mit [SEP]. Sequence-Classifier wurden
    aber trainiert, jeden Input als [CLS]...tokens...[SEP] zu sehen.
    Lösung: Sondertokens werden pro Chunk separat hinzugefügt.
    """
    if len(raw_ids) <= max_content:
        return [raw_ids]

    chunks = []
    start = 0
    while start < len(raw_ids):
        end = min(start + max_content, len(raw_ids))
        chunks.append(raw_ids[start:end])
        if end == len(raw_ids):
            break
        start = end - stride
    return chunks


@torch.no_grad()
def run_roberta(text: str, rob_model: RobertaDetModel,
                cfg: RobertaDetConfig | None = None) -> dict[str, Any]:
    """
    Berechnet den AI-Detektions-Score für einen Text.
    rob_model muss vorab per load_model() erstellt werden (einmalig pro Lauf).

    Rückgabe:
        roberta_score:       Aggregierter Score (0..1, höher = KI-verdächtiger)
        roberta_chunk_count: Anzahl verarbeiteter Chunks
        roberta_token_count: Gesamtzahl der Tokens im Text
    """
    cfg = cfg or RobertaDetConfig()

    # Tokenize OHNE Sondertokens → rohe Token-IDs für korrektes Chunking
    raw_ids: list[int] = rob_model.tokenizer.encode(text, add_special_tokens=False)
    total_tokens = len(raw_ids)

    if total_tokens == 0:
        return {"roberta_score": None, "roberta_chunk_count": 0, "roberta_token_count": 0}

    max_content = cfg.max_length - 2   # 510 Inhalts-Tokens; 2 für [CLS] und [SEP]
    chunks = _make_chunks(raw_ids, max_content, cfg.stride)

    cls_id = rob_model.tokenizer.cls_token_id
    sep_id = rob_model.tokenizer.sep_token_id

    scores: list[float] = []
    for chunk in chunks:
        # Jeder Chunk bekommt [CLS] vorne und [SEP] hinten → korrektes Format
        input_ids = [cls_id] + list(chunk) + [sep_id]
        attention_mask = [1] * len(input_ids)

        ids_t  = torch.tensor([input_ids],     dtype=torch.long, device=rob_model.device)
        mask_t = torch.tensor([attention_mask], dtype=torch.long, device=rob_model.device)

        out = rob_model.model(input_ids=ids_t, attention_mask=mask_t)

        # float32 für numerische Stabilität bei softmax (wichtig bei float16-Logits)
        probs = torch.softmax(out.logits.float(), dim=-1)
        ai_prob = probs[0, rob_model.ai_idx].item()

        if np.isfinite(ai_prob):
            scores.append(ai_prob)

    if not scores:
        return {"roberta_score": None, "roberta_chunk_count": 0, "roberta_token_count": total_tokens}

    agg = float(np.median(scores)) if cfg.aggregation == "median" else float(np.mean(scores))

    return {
        "roberta_score":       agg,
        "roberta_chunk_count": len(scores),
        "roberta_token_count": total_tokens,
    }
