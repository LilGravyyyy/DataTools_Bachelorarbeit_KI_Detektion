"""
Intrinsic Dimension Estimation (IDE) via PHD-Algorithmus.

Originalgetreue Umsetzung nach Tulchinskii et al. (2023):
  "Intrinsic Dimension Estimation for Robust Detection of AI-Generated Texts"
  NeurIPS 2023.

Methode:
  1. Text wird durch einen vortrainierten Transformer-Encoder (XLM-R) tokenisiert.
  2. Fuer jedes Token wird das kontextualisierte Embedding (letzter Hidden State)
     extrahiert. Sonder-Tokens ([CLS], [SEP]) werden entfernt.
  3. Die Token-Embeddings bilden eine Punktwolke im euklidischen Raum.
  4. Die intrinsische Dimension wird ueber Persistent Homology Dimension (PHD)
     geschaetzt: MST-Laengen auf Subsamples verschiedener Groessen,
     log-log-Regression der Steigung m, dann d = 1 / (1 - m).

Interpretation:
  niedriger ID-Score  -> topologisch einfach  -> KI-verdaechtig
  hoher ID-Score      -> topologisch komplex  -> menschlich

Referenzimplementierung: https://github.com/ArGintum/GPTID
Ausgabe: 3 Felder pro Rede (id_score, id_token_count, id_skipped).
"""

from __future__ import annotations

from dataclasses import dataclass
from threading import Thread
from typing import Any

import numpy as np
from scipy.spatial.distance import cdist
import torch
from transformers import AutoTokenizer, AutoModel

# XLM-RoBERTa: multilingualer Encoder, unterstuetzt Deutsch nativ.
# Tulchinskii et al. verwenden RoBERTa-base (EN) bzw. XLM-R (multilingual).
MODEL_NAME = "xlm-roberta-base"

# PHD-Parameter (aus Referenzimplementierung ArGintum/GPTID)
MIN_SUBSAMPLE = 40          # Minimale Subsample-Groesse fuer MST
INTERMEDIATE_POINTS = 7     # Anzahl Zwischenpunkte auf der log-log-Skala
MIN_TOKENS = 80             # Minimum Token-Anzahl fuer stabile Schaetzung


@dataclass
class IDEConfig:
    min_tokens: int = MIN_TOKENS
    device: str | None = None      # None => CPU; "cuda" fuer GPU


@dataclass
class IDEModel:
    """Haelt Tokenizer + Encoder-Modell — einmalig geladen, mehrfach verwendbar."""
    tokenizer: Any
    model: Any
    device: str


def load_model(cfg: IDEConfig) -> IDEModel:
    """Modell einmalig laden und als IDEModel zurueckgeben."""
    device = cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)
    model.to(device)
    model.eval()
    return IDEModel(tokenizer=tokenizer, model=model, device=device)


# ---------------------------------------------------------------------------
# PHD-Schaetzer (nach Tulchinskii et al. / ArGintum/GPTID)
# ---------------------------------------------------------------------------

def _prim_tree(adj_matrix: np.ndarray, alpha: float = 1.0) -> float:
    """Berechnet die Laenge des Minimum Spanning Tree (Prim-Algorithmus)."""
    n = adj_matrix.shape[0]
    infty = np.max(adj_matrix) + 10.0

    dst = np.full(n, infty)
    visited = np.zeros(n, dtype=bool)
    ancestor = np.full(n, -1, dtype=int)

    v = 0
    s = 0.0
    for _ in range(n - 1):
        visited[v] = True
        mask = adj_matrix[v] < dst
        ancestor[mask] = v
        dst = np.minimum(dst, adj_matrix[v])
        dst[visited] = infty

        v = np.argmin(dst)
        s += adj_matrix[v, ancestor[v]] ** alpha

    return float(s)


def _calc_phd_single(
    X: np.ndarray,
    test_n: range,
    n_points: int,
    n_points_min: int,
    alpha: float,
    results: np.ndarray,
    thread_id: int,
) -> None:
    """Einzelner PHD-Durchlauf (wird in separatem Thread ausgefuehrt)."""
    lengths = []
    for n in test_n:
        restarts = n_points_min if X.shape[0] <= 2 * n else n_points
        reruns = np.ones(restarts)
        for i in range(restarts):
            idx = np.random.choice(X.shape[0], size=n, replace=False)
            sub = X[idx]
            reruns[i] = _prim_tree(cdist(sub, sub, metric="euclidean"), alpha)
        lengths.append(np.median(reruns))

    lengths = np.array(lengths)
    x = np.log(np.array(list(test_n), dtype=float))
    y = np.log(lengths)
    N = len(x)
    # Lineare Regression: Steigung m via Least-Squares-Formel
    results[thread_id] = (N * (x * y).sum() - x.sum() * y.sum()) / (
        N * (x ** 2).sum() - x.sum() ** 2
    )


def _phd(X: np.ndarray, alpha: float = 1.0, n_reruns: int = 3,
         n_points: int = 9, n_points_min: int = 3) -> float:
    """
    Persistent Homology Dimension (PHD) Schaetzer.

    Berechnet MST-Laengen auf Subsamples verschiedener Groessen,
    ermittelt die Steigung m der log(n)-log(MST)-Regression,
    und gibt d = 1 / (1 - m) zurueck.

    Parameter folgen der Referenzimplementierung (ArGintum/GPTID).
    """
    mx_points = X.shape[0]
    mn_points = MIN_SUBSAMPLE
    step = (mx_points - mn_points) // INTERMEDIATE_POINTS

    if step < 1:
        return float("nan")

    test_n = range(mn_points, mx_points - step, step)
    if len(test_n) < 2:
        return float("nan")

    results = np.zeros(n_reruns)
    threads = []
    for i in range(n_reruns):
        t = Thread(
            target=_calc_phd_single,
            args=(X, test_n, n_points, n_points_min, alpha, results, i),
        )
        threads.append(t)
        t.start()
    for t in threads:
        t.join()

    m = float(np.mean(results))
    if m >= 1.0:
        return float("nan")
    return 1.0 / (1.0 - m)


# ---------------------------------------------------------------------------
# Token-Embedding-Extraktion
# ---------------------------------------------------------------------------

def _extract_token_embeddings(text: str, ide_model: IDEModel) -> np.ndarray:
    """
    Extrahiert kontextualisierte Token-Embeddings (letzter Hidden State)
    aus XLM-R. Sonder-Tokens ([CLS], [SEP]) werden entfernt.

    Gibt ein NumPy-Array der Form (n_tokens, hidden_dim) zurueck.
    """
    inputs = ide_model.tokenizer(
        text, truncation=True, max_length=512, return_tensors="pt"
    )
    inputs = {k: v.to(ide_model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = ide_model.model(**inputs)

    # outputs.last_hidden_state: (1, seq_len, hidden_dim)
    # [1:-1] entfernt [CLS] am Anfang und [SEP] am Ende
    embeddings = outputs.last_hidden_state[0, 1:-1, :].cpu().numpy()
    return embeddings


# ---------------------------------------------------------------------------
# Oeffentliche API (unveraendertes Interface fuer Pipeline)
# ---------------------------------------------------------------------------

def run_ide(text: str, ide_model: IDEModel,
            cfg: IDEConfig | None = None) -> dict[str, Any]:
    """
    Berechnet den intrinsischen Dimensions-Score (PHD) einer Rede.

    Eingabe: Volltext der Rede (text_clean_flat).
    ide_model muss vorab per load_model() erstellt werden (einmalig pro Lauf).

    Interpretation:
        niedriger ID-Score  -> topologisch einfach  -> KI-verdaechtig
        hoher ID-Score      -> topologisch komplex  -> menschlich
    """
    cfg = cfg or IDEConfig()

    # Tokenisiere vorab, um Token-Anzahl zu pruefen
    token_ids = ide_model.tokenizer.encode(text, truncation=True, max_length=512)
    # Ohne Sonder-Tokens: [CLS] und [SEP] abziehen
    n_tokens = len(token_ids) - 2

    if n_tokens < cfg.min_tokens:
        return {
            "id_score": None,
            "id_token_count": n_tokens,
            "id_skipped": True,
        }

    X = _extract_token_embeddings(text, ide_model)
    score = _phd(X)

    return {
        "id_score": score if np.isfinite(score) else None,
        "id_token_count": int(X.shape[0]),
        "id_skipped": False,
    }
