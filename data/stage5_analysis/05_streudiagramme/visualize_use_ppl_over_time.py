"""
Visualisiert den Perplexitäts-Median (ppl_median) aller Reden
mit 379,5–7590 Wörtern als Zeitreihe (chronologisch nach Datum).
"""

import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates

NDJSON_PATH = Path(__file__).resolve().parents[2] / "stage4_detector_scores" / "detector_scores.ndjson"
OUTPUT_PATH = Path(__file__).resolve().parent / "ppl_median_over_time.png"

MIN_WORDS = 379.5
MAX_WORDS = 7590


def main():
    records = []

    with open(NDJSON_PATH, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            wc = row["word_count"]
            if MIN_WORDS <= wc <= MAX_WORDS and row["ppl_median"] is not None:
                records.append({
                    "datum": datetime.strptime(row["datum"], "%Y-%m-%d"),
                    "ppl_median": row["ppl_median"],
                })

    records.sort(key=lambda r: r["datum"])
    print(f"Reden im Bereich {MIN_WORDS}–{MAX_WORDS} Wörter: {len(records):,}")

    dates = [r["datum"] for r in records]
    scores = [r["ppl_median"] for r in records]

    # --- Plot ---
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(dates, scores, linewidth=0.4, alpha=0.6, color="steelblue")

    ax.set_xlabel("Datum")
    ax.set_ylabel("Perplexität (Median)")
    ax.set_title(f"Perplexitäts-Median über die Zeit  (n = {len(records):,}, {MIN_WORDS}–{MAX_WORDS} Wörter)")

    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=[4, 7, 10]))
    fig.autofmt_xdate()

    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(OUTPUT_PATH, dpi=200)
    print(f"Plot gespeichert: {OUTPUT_PATH}")
    plt.show()


if __name__ == "__main__":
    main()
