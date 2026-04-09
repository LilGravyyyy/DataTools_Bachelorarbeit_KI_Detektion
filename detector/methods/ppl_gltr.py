"""
GLTR-Methode: Perplexitaet und Token-Rang-Verteilung.

Nutzt ein deutsches GPT-2-Modell (dbmdz/german-gpt2) um zu messen, wie
"ueberraschend" ein Text fuer das Sprachmodell ist. KI-generierter Text
folgt den gelernten Mustern enger und erzeugt niedrigere Perplexitaet
und hoehere Top-10-Token-Anteile.

Perplexitaet: Shannon (1948), Jelinek et al. (1977), Solaiman et al. (2019)
Token-Rang (d_rank): Gehrmann et al. (2019), GLTR, ACL 2019

Ausgabe: 8 Scores pro Rede (siehe run_gltr).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from helper.chunking import make_chunks

MODEL_NAME = "dbmdz/german-gpt2"


@dataclass
class GLTRConfig:
    chunk_tokens: int = 512
    overlap_tokens: int = 50
    min_tokens_per_chunk: int = 50
    device: str | None = None              # None => auto
    dtype: str = "float32"                 # "float16" nur GPU


@dataclass
class GLTRModel:
    """Hält Tokenizer, Modell und Device – einmalig geladen, mehrfach verwendbar."""
    tok: Any
    model: Any
    device: torch.device


def _device(cfg: GLTRConfig) -> torch.device:
    """Bestimmt das Zielgeraet: explizit aus Config oder auto-detect (CUDA/CPU)."""
    if cfg.device:
        return torch.device(cfg.device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(cfg: GLTRConfig) -> GLTRModel:
    """Modell einmalig laden und als GLTRModel zurückgeben."""
    device = _device(cfg)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

    if cfg.dtype == "float16":
        if device.type != "cuda":
            raise ValueError("float16 nur auf CUDA sinnvoll.")
        model = model.half()

    model.to(device)
    model.eval()
    return GLTRModel(tok=tok, model=model, device=device)


@torch.no_grad()
def _ppl_for_ids(model, input_ids: torch.Tensor, vocab_size: int) -> float | None:
    """Berechnet die Perplexitaet fuer eine Token-ID-Sequenz. None bei ungueltigem Input."""
    # Sicherheitscheck: Token-IDs ausserhalb des Vokabulars loesen CUDA-Asserts aus
    if input_ids.max().item() >= vocab_size or input_ids.min().item() < 0:
        return None
    out = model(input_ids=input_ids, labels=input_ids)
    return float(torch.exp(out.loss).item())


@torch.no_grad()
def perplexity_chunked(text: str, gltr_model: GLTRModel, cfg: GLTRConfig) -> dict[str, Any]:
    """Berechnet die Median-Perplexitaet ueber alle Chunks eines Textes."""
    token_ids = gltr_model.tok.encode(text)
    chunks = make_chunks(token_ids, cfg.chunk_tokens, cfg.overlap_tokens, cfg.min_tokens_per_chunk)
    if not chunks:
        return {"ppl_median": None, "token_count": len(token_ids), "chunk_count": 0}

    vocab_size = gltr_model.model.config.vocab_size
    ppls = []
    for ch in chunks:
        ids = torch.tensor([ch], dtype=torch.long, device=gltr_model.device)
        ppl = _ppl_for_ids(gltr_model.model, ids, vocab_size)
        if ppl is not None:
            ppls.append(ppl)

    if not ppls:
        return {"ppl_median": None, "token_count": len(token_ids), "chunk_count": 0}

    return {
        "ppl_median": float(np.median(ppls)),
        "token_count": len(token_ids),
        "chunk_count": len(chunks),
    }


@torch.no_grad()
def gltr_rank_buckets(text: str, gltr_model: GLTRModel, cfg: GLTRConfig,
                      bucket_ks: tuple[int, int, int] = (10, 100, 1000)) -> dict[str, Any]:
    """
    GLTR: Token-Ränge über den gesamten Text via Chunking berechnen und aggregieren.
    Rang = Position des tatsächlichen Tokens in der vom Modell vorhergesagten Verteilung.
    AI-Text: viele Tokens in Top-10/100 (Modell „erwartet" sie).
    Menschlicher Text: mehr Tokens in höheren Rängen / Rest.
    """
    token_ids = gltr_model.tok.encode(text)
    if len(token_ids) < 2:
        return {
            "gltr_top10_frac": None, "gltr_top100_frac": None,
            "gltr_top1000_frac": None, "gltr_rest_frac": None,
            "gltr_tokens_used": len(token_ids),
        }

    chunks = make_chunks(token_ids, cfg.chunk_tokens, cfg.overlap_tokens, cfg.min_tokens_per_chunk)
    if not chunks:
        return {
            "gltr_top10_frac": None, "gltr_top100_frac": None,
            "gltr_top1000_frac": None, "gltr_rest_frac": None,
            "gltr_tokens_used": len(token_ids),
        }

    all_ranks: list[int] = []
    for ch in chunks:
        if len(ch) < 2:
            continue
        input_ids = torch.tensor([ch], dtype=torch.long, device=gltr_model.device)
        out = gltr_model.model(input_ids=input_ids)
        logits = out.logits                                           # [1, seq, vocab]

        next_token_ids = input_ids[:, 1:]                            # [1, seq-1]
        pred_logits   = logits[:, :-1, :]                            # [1, seq-1, vocab]

        # Sicherheitscheck: gather() mit Out-of-range Indices löst CUDA-Assert aus
        vocab_size = pred_logits.size(-1)
        if next_token_ids.max().item() >= vocab_size or next_token_ids.min().item() < 0:
            continue

        true_logits   = pred_logits.gather(-1, next_token_ids.unsqueeze(-1)).squeeze(-1)
        ranks = (pred_logits > true_logits.unsqueeze(-1)).sum(dim=-1) + 1  # [1, seq-1]
        all_ranks.extend(ranks.squeeze(0).cpu().tolist())

    if not all_ranks:
        return {
            "gltr_top10_frac": None, "gltr_top100_frac": None,
            "gltr_top1000_frac": None, "gltr_rest_frac": None,
            "gltr_tokens_used": 0,
        }

    ranks_arr = np.array(all_ranks)
    k10, k100, k1000 = bucket_ks
    top10   = float(np.mean(ranks_arr <= k10))
    top100  = float(np.mean(ranks_arr <= k100))
    top1000 = float(np.mean(ranks_arr <= k1000))
    rest    = float(1.0 - top1000)

    return {
        "gltr_top10_frac":   top10,
        "gltr_top100_frac":  top100,
        "gltr_top1000_frac": top1000,
        "gltr_rest_frac":    rest,
        "gltr_tokens_used":  len(all_ranks),
    }


def run_gltr(text_clean_flat: str,
             gltr_model: GLTRModel,
             cfg: GLTRConfig | None = None) -> dict[str, Any]:
    """
    Berechnet alle GLTR-Metriken für einen Text.
    gltr_model muss vorab per load_model() erstellt werden (einmalig pro Lauf).
    """
    cfg = cfg or GLTRConfig()

    ppl  = perplexity_chunked(text_clean_flat, gltr_model, cfg)
    gltr = gltr_rank_buckets(text_clean_flat, gltr_model, cfg)

    return {**ppl, **gltr}
