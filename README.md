# DataTools — KI-Text-Erkennung in Bundestagsreden

Software-Komponente zur Bachelorarbeit: Erkennung von KI-generiertem Text in Plenarprotokollen des Deutschen Bundestags.

> **Bachelorarbeit:** Eine detaillierte Beschreibung der verwendeten Methoden, des theoretischen Hintergrunds und der Ergebnisse befindet sich in der Bachelorarbeit:
>
> **Erkennung von KI-gestuetzter Sprachverwendung in Bundestagsreden: Eine quantitative Analyse anhand parlamentarischer Redetexte**

---

## Was macht dieses Projekt?

Das Projekt untersucht, ob sich in deutschen Bundestagsreden nach dem Aufkommen von ChatGPT (ab 2023) messbare Veraenderungen in KI-typischen Textmerkmalen zeigen. Dazu werden 5 komplementaere Detektormethoden auf ca. 42.000 Reden angewendet und die Ergebnisse statistisch auf zeitliche Trends analysiert. In der Bachelorarbeit werden davon 3 Verfahren (Perplexitaet, Binoculars, GLTR) ausgewertet; RoBERTa und Intrinsic Dimension wurden aus methodischen Gruenden ausgeschlossen (siehe Kapitel 4, Abschnitt 4.4).

---

## Pipeline-Uebersicht

Die gesamte Pipeline laesst sich ueber einen einzigen Befehl starten:

```bash
python main.py
```

Jeder Schritt wird einzeln erklaert und kann per `y/n` ausgefuehrt oder uebersprungen werden.

### Die 5 Schritte

| Step | Modul | Beschreibung |
|------|-------|-------------|
| 1 | **Collector** | Laedt Plenarprotokolle ueber die DIP-API des Bundestags herunter |
| 2 | **Step 2 - Protokolle minimieren** | Reduziert Rohprotokolle auf die relevanten Felder (ID, Datum, Text) |
| 3 | **Step 3 - Reden extrahieren** | Parst einzelne Reden aus den Protokollen anhand von Sprecher-Headern |
| 4 | **Step 4 - Reden bereinigen & validieren** | Bereinigt Text, extrahiert Sprecher-Infos, filtert zu kurze Reden |
| 5 | **Step 5 - Detektoren anwenden** | Wendet 5 KI-Detektormethoden an und erzeugt 19 Scores pro Rede |

Technische Mapping-Namen (intern):
- Step 1 -> `stage0_raw`
- Step 2 -> `stage1_protocols_min`
- Step 3 -> `stage2_speeches_parsed`
- Step 4 -> `stage3_speeches_master`
- Step 5 -> `stage4_detector_scores`

### Datenfluss

```
DIP-API
  |
  v
data/stage0_raw/                       Rohe Plenarprotokolle (NDJSON)
  |  [Step 1: Collector]
  v
data/stage1_protocols_min/             Minimierte Protokolle
  |  [Step 2: Protokolle minimieren]
  v
data/stage2_speeches_parsed/           Einzelne Reden
  |  [Step 3: Reden extrahieren]
  v
data/stage3_speeches_master/           Bereinigte & validierte Reden
  |  [Step 4: Reden bereinigen & validieren]
  v
data/stage4_detector_scores/           Detektor-Scores pro Rede
  |  [Step 5: Detektoren anwenden]
  v
data/stage5_analysis/                  Statistische Auswertungen, Plots & CSV
```

---

## Detektormethoden

Die folgenden 5 Methoden werden auf jede Rede angewendet. Jede Methode liefert kontinuierliche Scores (keine harten Labels). Perplexitaet und GLTR werden in einem gemeinsamen Skript (`ppl_gltr.py`) berechnet, da beide dasselbe Sprachmodell nutzen.

> **Detaillierte Erklaerungen mit Formeln und Interpretation: siehe Bachelorarbeit, Kapitel 4 (Methodik), Abschnitte 4.3–4.4**

| # | Methode | Modell | Was es misst | Scores |
|---|---------|--------|-------------|--------|
| 1 | **Perplexitaet** | German GPT-2 | Vorhersagbarkeit der Tokensequenz | 3 |
| 2 | **GLTR** | German GPT-2 | Token-Rang-Verteilung (Top-10, Top-100, Top-1000, Rest) | 5 |
| 3 | **Binoculars** | 2x Qwen2.5-1.5B | Divergenz zwischen zwei verwandten Sprachmodellen | 3 |
| 4 | **RoBERTa** | chatgpt-detector-roberta | Supervised Classifier (P(KI\|Text)) | 3 |
| 5 | **Intrinsic Dimension** | XLM-RoBERTa | Topologische Komplexitaet via PHD | 3 |

---

## Statistische Analyse

> **Auswertungsmethodik: siehe Bachelorarbeit, Kapitel 4 (Methodik), Abschnitt 4.5; Implementierung: Kapitel 5 (Durchfuehrung), Abschnitte 5.7–5.10; Ergebnisse: Kapitel 6**

Die statistische Auswertung befindet sich in `data/stage5_analysis/` und ist in thematische Unterordner gegliedert:

| Ordner | Beschreibung |
|--------|-------------|
| `01_datensatz_uebersicht/` | Verteilungen, deskriptive Statistiken, Chunk-Analyse |
| `02_reden_pro_quartal/` | Redenanzahl pro Quartal, Sitzungstage |
| `03_quartalsaggregation/` | Quartalsweise Score-Aggregation, Standardfehler |
| `04_trendanalyse/` | WLS-Trendanalysen, Piecewise Regression |
| `05_streudiagramme/` | Streudiagramme und Score-Zeitreihen |
| `06_validierung/` | Ausreisser-Erkennung und -Validierung |
| `07_vorarbeit/` | Hilfsskripte (Filterung, Datenqualitaet) |
| `08_corona_frequenz/` | Corona-Schluesselwort-Frequenzanalyse pro Quartal |

---

## Installation

### Voraussetzungen

- Python >= 3.10
- GPU mit CUDA empfohlen fuer Step 5 (Detektoren), CPU funktioniert aber auch
- API-Key fuer die DIP-API des Bundestags (nur fuer Step 1)

### Setup

```bash
# 1. Repository klonen
git clone <repository-url>
cd DataTools_Bachelor_WiSe_2025-2026

# 2. Virtuelle Umgebung erstellen
python -m venv .venv
source .venv/bin/activate        # Linux/Mac
# .venv\Scripts\activate         # Windows

# 3. Abhaengigkeiten installieren
pip install -r requirements.txt

# 4. Projekt im Entwicklungsmodus installieren (fuer interne Imports)
pip install -e .

# 5. API-Key einrichten (nur fuer Step 1: Collector)
#    Datei erstellen: data/sensitives/keys.json
#    Inhalt: {"bip-api-key": "DEIN_API_KEY"}
```

### Abhaengigkeiten

| Paket | Verwendung |
|-------|-----------|
| `torch` | GPU-Inferenz fuer GLTR, Binoculars, RoBERTa |
| `transformers` | Vortrainierte Sprachmodelle (GPT-2, Qwen, RoBERTa) |
| `scipy` | Distanzberechnung fuer PHD-Algorithmus (Intrinsic Dimension) |
| `statsmodels` | Statistische Modelle (OLS, WLS, HAC) fuer Analyse |
| `numpy`, `pandas` | Numerische Berechnungen und Datenverarbeitung |
| `requests` | HTTP-Anfragen an die DIP-API |
| `tqdm` | Fortschrittsbalken in der Detektor-Pipeline |

---

## Projektstruktur

```
DataTools_Bachelor_WiSe_2025-2026/
|
|-- main.py                     Haupteinstiegspunkt (interaktive Pipeline)
|-- requirements.txt            Python-Abhaengigkeiten
|-- pyproject.toml              Paket-Konfiguration
|
|-- collector/                  Step 1: Datensammlung
|   +-- stage0_fetch_protocols.py  DIP-API Client (Plenarprotokolle herunterladen)
|
|-- cleaner/                    Steps 2–4: Datenverarbeitung
|   |-- stage1_protocols_min.py Protokolle minimieren
|   |-- stage2_parse_speeches.py Reden extrahieren
|   +-- stage3_clean_validate.py Bereinigen & validieren
|
|-- detector/                   Step 5: KI-Detektion
|   |-- stage4_detector_scores_pipeline.py             Batch-Pipeline (Checkpoint/Resume)
|   +-- methods/
|       |-- ppl_gltr.py         GLTR (Perplexity, Burstiness, Token Ranks)
|       |-- binoculars.py       Binoculars (Zwei-Modell-Divergenz)
|       |-- roberta_detector.py RoBERTa Supervised Classifier
|       +-- intrinsic_dimension.py Intrinsic Dimension (PHD)
|
|-- helper/                     Gemeinsame Hilfsfunktionen
|   |-- paths.py                Zentrale Pfad-Definitionen
|   |-- io.py                   NDJSON Lese-/Schreibfunktionen
|   +-- chunking.py             Sliding-Window-Chunking
|
+-- data/
    |-- sensitives/             API-Keys (nicht im Git)
    |-- stage0_raw/             Rohe API-Downloads
    |-- stage1_protocols_min/   Minimierte Protokolle
    |-- stage2_speeches_parsed/ Einzelne Reden
    |-- stage3_speeches_master/ Bereinigte & validierte Reden
    |-- stage4_detector_scores/ Detektor-Scores pro Rede
    +-- stage5_analysis/        Statistische Auswertungen (01–08 Unterordner)
```

---

## Technische Details

### Dateinamenskonvention

Alle NDJSON-Dateien folgen ueber saemtliche Stages hinweg einem einheitlichen Namensschema:

```
ID<Timestamp>_S<Startdatum>_E<Enddatum>.ndjson
```

Beispiel: `ID2026-03-12-T14-56_S2018-01-01_E2018-12-31.ndjson`

- **ID**: Zeitstempel des Pipeline-Laufs (wann die Datei erzeugt wurde)
- **S**: Startdatum des Abfragezeitraums
- **E**: Enddatum des Abfragezeitraums

Pro Abfragejahr entsteht eine Datei. Die Konvention bleibt ueber alle Stages (stage0 bis stage4) unveraendert.

### Streaming-Verarbeitung

Die Bereinigungsstufen (Stage 1 bis 3) verarbeiten Datensaetze im Streaming-Verfahren: Jeder Datensatz wird einzeln aus der Eingabedatei gelesen, transformiert und direkt in die Ausgabedatei geschrieben. Der gesamte Datensatz wird nie vollstaendig in den Arbeitsspeicher geladen. Technisch wird dies ueber Python-Generatoren (`yield`) umgesetzt.

### Qualitaetskontrolle

Jede Pipeline-Stufe erzeugt neben den eigentlichen Ausgabedaten zwei Metadaten-Dateien im jeweiligen `extra/`-Unterverzeichnis:

- **Stats-Datei**: Anzahl gelesener, geschriebener und verworfener Datensaetze
- **Manifest-Datei**: Zeitstempel des Laufs, verwendete Input-/Output-Pfade und alle Parameter

---

## Lizenz

MIT License
