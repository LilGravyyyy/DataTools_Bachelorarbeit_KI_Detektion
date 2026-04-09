"""
Gemeinsame Chunking-Logik fuer Sliding-Window-Tokenverarbeitung.

Verwendet von: GLTR (ppl_gltr.py) und Binoculars (binoculars.py).

RoBERTa nutzt eine eigene Variante mit [CLS]/[SEP]-Wrapping pro Chunk
und bleibt daher in roberta_detector.py separat implementiert.
"""

from __future__ import annotations

from typing import List


def make_chunks(
    token_ids: List[int],
    chunk_size: int,
    overlap: int,
    min_tokens: int,
) -> List[List[int]]:
    """
    Sliding-Window-Chunking auf Token-ID-Listen.

    Parameter:
        token_ids:  Vollstaendige Token-ID-Sequenz des Textes.
        chunk_size: Maximale Anzahl Tokens pro Chunk.
        overlap:    Ueberlappung zwischen aufeinanderfolgenden Chunks.
        min_tokens: Minimum-Tokens pro Chunk (kuerzere werden verworfen).

    Rueckgabe:
        Liste von Token-ID-Listen (Chunks).
    """
    step = max(1, chunk_size - overlap)
    chunks = []
    for start in range(0, len(token_ids), step):
        chunk = token_ids[start:start + chunk_size]
        if len(chunk) >= min_tokens:
            chunks.append(chunk)
    return chunks
