"""CEFR wordlist -> cleaned, deduped training corpus."""
from __future__ import annotations

import csv
from pathlib import Path

_CEFR_ORDER = {"A1": 0, "A2": 1, "B1": 2, "B2": 3, "C1": 4, "C2": 5}


def load_cefr_corpus(raw_csv_path: str | Path) -> list[dict]:
    """Read the raw `headword,CEFR` CSV and return a cleaned, deduped list.

    Cleaning rules:
    - Slash variants ("analyze/analyse") keep only the first form; variants
      embed almost identically and would just duplicate points in the cloud.
    - Duplicate headwords keep the lowest (easiest) CEFR level.
    - Multi-word entries ("air conditioning") are kept as-is.
    - Result is sorted alphabetically by word for stable ordering.
    """
    best: dict[str, str] = {}
    with open(raw_csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            headword = row["headword"].strip()
            cefr = row["CEFR"].strip()
            word = headword.split("/")[0].strip()
            if not word or cefr not in _CEFR_ORDER:
                continue
            if word not in best or _CEFR_ORDER[cefr] < _CEFR_ORDER[best[word]]:
                best[word] = cefr

    return [{"word": w, "cefr": best[w]} for w in sorted(best)]


def write_corpus_csv(entries: list[dict], out_path: str | Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["word", "cefr"])
        writer.writeheader()
        writer.writerows(entries)


def prepare_corpus(raw_csv_path: str | Path, out_csv_path: str | Path) -> list[dict]:
    """Load, clean, and persist the corpus in one step. Idempotent."""
    entries = load_cefr_corpus(raw_csv_path)
    write_corpus_csv(entries, out_csv_path)
    return entries


if __name__ == "__main__":
    entries = prepare_corpus("data/cefr_words_raw.csv", "data/corpus_clean.csv")
    print(f"wrote {len(entries)} cleaned words to data/corpus_clean.csv")
