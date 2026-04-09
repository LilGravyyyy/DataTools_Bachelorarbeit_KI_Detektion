"""
Analyse der Sitzungstage des Deutschen Bundestags anhand der Rohdaten (stage0_raw).
Identifiziert Lücken (Tage/Zeiträume ohne Plenarprotokolle) und erstellt:
  1. Kalender-Heatmap (Sitzungen pro Monat je Jahr)
  2. Tabelle der längsten sitzungsfreien Zeiträume
  3. Sitzungen pro Quartal als Balkendiagramm
"""

import json
import os
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

# ---------------------------------------------------------------------------
# Konfiguration
# ---------------------------------------------------------------------------
RAW_DIR = Path(__file__).resolve().parents[3] / "stage0_raw"
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# Nur Jahre im Untersuchungszeitraum (2018-2025), 2026 ist noch unvollständig
YEAR_MIN = 2018
YEAR_MAX = 2025

# ---------------------------------------------------------------------------
# 1. Daten einlesen – alle Sitzungsdaten extrahieren
# ---------------------------------------------------------------------------
session_dates: set[str] = set()

for fpath in sorted(RAW_DIR.glob("*.ndjson")):
    with open(fpath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            datum = rec.get("datum") or rec.get("fundstelle", {}).get("datum")
            if datum:
                session_dates.add(datum)

# In sortierte Liste umwandeln
session_dates_sorted = sorted(session_dates)
print(f"Insgesamt {len(session_dates_sorted)} einzigartige Sitzungstage geladen.")
print(f"Zeitraum: {session_dates_sorted[0]} bis {session_dates_sorted[-1]}")

# Nur Untersuchungszeitraum
session_dates_filtered = [
    d for d in session_dates_sorted
    if YEAR_MIN <= int(d[:4]) <= YEAR_MAX
]
print(f"Im Untersuchungszeitraum ({YEAR_MIN}–{YEAR_MAX}): {len(session_dates_filtered)} Sitzungstage\n")

session_set = set(session_dates_filtered)

# ---------------------------------------------------------------------------
# 2. Lückenanalyse – zusammenhängende Zeiträume ohne Sitzungen
# ---------------------------------------------------------------------------
dates_dt = sorted([datetime.strptime(d, "%Y-%m-%d") for d in session_dates_filtered])

gaps = []
for i in range(1, len(dates_dt)):
    delta = (dates_dt[i] - dates_dt[i - 1]).days
    if delta > 1:
        gap_start = dates_dt[i - 1] + timedelta(days=1)
        gap_end = dates_dt[i] - timedelta(days=1)
        gaps.append({
            "start": gap_start.strftime("%Y-%m-%d"),
            "end": gap_end.strftime("%Y-%m-%d"),
            "days": delta - 1,
            "last_session": dates_dt[i - 1].strftime("%Y-%m-%d"),
            "next_session": dates_dt[i].strftime("%Y-%m-%d"),
        })

gaps_sorted = sorted(gaps, key=lambda g: g["days"], reverse=True)

print("=" * 72)
print("TOP 20 – Längste Zeiträume ohne Plenarsitzung")
print("=" * 72)
print(f"{'#':>3}  {'Von':<12} {'Bis':<12} {'Tage':>5}  Kontext")
print("-" * 72)
for i, g in enumerate(gaps_sorted[:20], 1):
    start_dt = datetime.strptime(g["start"], "%Y-%m-%d")
    # Kontext: Sommerpause? Jahreswechsel? Wahl?
    month = start_dt.month
    if 7 <= month <= 9:
        ctx = "Sommerpause"
    elif month == 12 or month == 1:
        ctx = "Jahreswechsel / Winterpause"
    elif month >= 9 and "2021" in g["start"]:
        ctx = "Bundestagswahl Sep 2021 / Koalitionsverhandlungen"
    elif month >= 2 and "2025" in g["start"]:
        ctx = "Bundestagswahl Feb 2025 / Koalitionsverhandlungen"
    else:
        ctx = ""
    print(f"{i:>3}  {g['start']:<12} {g['end']:<12} {g['days']:>5}  {ctx}")

# ---------------------------------------------------------------------------
# 3. Sitzungen pro Monat je Jahr  (Heatmap-Daten)
# ---------------------------------------------------------------------------
month_counts = defaultdict(lambda: defaultdict(int))
for d in session_dates_filtered:
    y, m = int(d[:4]), int(d[5:7])
    month_counts[y][m] += 1

years = list(range(YEAR_MIN, YEAR_MAX + 1))
months = list(range(1, 13))
month_labels = ["Jan", "Feb", "Mär", "Apr", "Mai", "Jun",
                "Jul", "Aug", "Sep", "Okt", "Nov", "Dez"]

heatmap_data = np.zeros((len(years), 12), dtype=int)
for yi, y in enumerate(years):
    for mi, m in enumerate(months):
        heatmap_data[yi, mi] = month_counts[y][m]

# ---------------------------------------------------------------------------
# 4. Visualisierung – Kalender-Heatmap
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(12, 5))
cmap = plt.cm.YlOrRd
cmap.set_under("white")

im = ax.imshow(heatmap_data, cmap=cmap, aspect="auto", vmin=0.5,
               vmax=heatmap_data.max())

ax.set_xticks(range(12))
ax.set_xticklabels(month_labels, fontsize=10)
ax.set_yticks(range(len(years)))
ax.set_yticklabels(years, fontsize=10)

# Zahlenwerte in die Zellen schreiben
for yi in range(len(years)):
    for mi in range(12):
        val = heatmap_data[yi, mi]
        color = "white" if val >= 6 else "black"
        if val == 0:
            ax.text(mi, yi, "–", ha="center", va="center",
                    fontsize=10, color="grey")
        else:
            ax.text(mi, yi, str(val), ha="center", va="center",
                    fontsize=10, fontweight="bold", color=color)

cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
cbar.set_label("Anzahl Sitzungstage", fontsize=10)

ax.set_title("Plenarsitzungstage des Bundestags pro Monat (2018–2025)",
             fontsize=13, fontweight="bold", pad=12)
ax.set_xlabel("Monat", fontsize=11)
ax.set_ylabel("Jahr", fontsize=11)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "heatmap_sitzungstage_pro_monat.png", dpi=200,
            bbox_inches="tight")
plt.savefig(OUTPUT_DIR / "heatmap_sitzungstage_pro_monat.pdf",
            bbox_inches="tight")
print(f"\nHeatmap gespeichert: {OUTPUT_DIR / 'heatmap_sitzungstage_pro_monat.png'}")

# ---------------------------------------------------------------------------
# 5. Visualisierung – Sitzungstage pro Quartal (Balkendiagramm)
# ---------------------------------------------------------------------------
quarter_counts = defaultdict(int)
for d in session_dates_filtered:
    y, m = int(d[:4]), int(d[5:7])
    q = (m - 1) // 3 + 1
    quarter_counts[(y, q)] += 1

q_labels = []
q_values = []
for y in years:
    for q in range(1, 5):
        q_labels.append(f"{y}\nQ{q}")
        q_values.append(quarter_counts.get((y, q), 0))

fig2, ax2 = plt.subplots(figsize=(16, 5))
colors = []
for v in q_values:
    if v == 0:
        colors.append("#d62728")
    elif v <= 5:
        colors.append("#ff7f0e")
    else:
        colors.append("#1f77b4")

bars = ax2.bar(range(len(q_labels)), q_values, color=colors, edgecolor="white",
               linewidth=0.5)
ax2.set_xticks(range(len(q_labels)))
ax2.set_xticklabels(q_labels, fontsize=7, rotation=0)
ax2.set_ylabel("Anzahl Sitzungstage", fontsize=11)
ax2.set_title("Plenarsitzungstage des Bundestags pro Quartal (2018–2025)",
              fontsize=13, fontweight="bold")
ax2.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))

# Werte über den Balken
for bar, val in zip(bars, q_values):
    ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
             str(val), ha="center", va="bottom", fontsize=7, fontweight="bold")

# Legende
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor="#d62728", label="0 Sitzungstage"),
    Patch(facecolor="#ff7f0e", label="1–5 Sitzungstage"),
    Patch(facecolor="#1f77b4", label="> 5 Sitzungstage"),
]
ax2.legend(handles=legend_elements, loc="upper right", fontsize=9)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "balken_sitzungstage_pro_quartal.png", dpi=200,
            bbox_inches="tight")
plt.savefig(OUTPUT_DIR / "balken_sitzungstage_pro_quartal.pdf",
            bbox_inches="tight")
print(f"Balkendiagramm gespeichert: {OUTPUT_DIR / 'balken_sitzungstage_pro_quartal.png'}")

# ---------------------------------------------------------------------------
# 6. Tabelle der Lücken als CSV (für LaTeX-Import)
# ---------------------------------------------------------------------------
gaps_df = pd.DataFrame(gaps_sorted)
gaps_df.to_csv(OUTPUT_DIR / "luecken_ohne_sitzung.csv", index=False)
print(f"Lücken-CSV gespeichert: {OUTPUT_DIR / 'luecken_ohne_sitzung.csv'}")

# ---------------------------------------------------------------------------
# 7. Zusammenfassung pro Jahr
# ---------------------------------------------------------------------------
print("\n" + "=" * 50)
print("Sitzungstage pro Jahr")
print("=" * 50)
for y in years:
    total = sum(month_counts[y][m] for m in months)
    print(f"  {y}: {total:>3} Sitzungstage")

# Gesamtstatistik
all_days = (dates_dt[-1] - dates_dt[0]).days + 1
print(f"\nGesamtzeitraum: {all_days} Kalendertage")
print(f"Davon Sitzungstage: {len(session_dates_filtered)}")
print(f"Davon sitzungsfrei: {all_days - len(session_dates_filtered)}")
print(f"Anteil Sitzungstage: {len(session_dates_filtered)/all_days*100:.1f}%")

plt.show()
