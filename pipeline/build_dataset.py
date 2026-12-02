"""Build the enhanced Khowar-English dataset (v2) from the source dictionary.

v1 (data/raw/KH_v1.csv) was produced by reading the PDF line by line, which
truncated every English sentence that wrapped onto a second line, dropped the
romanisation and part-of-speech, and kept the PDF noise in the Khowar text.

v2 parses the .docx edition of the dictionary as a stream of script runs and
recovers its structure:

    HEADWORD  romanisation  POS  gloss (may wrap over several lines)
      (1) Khowar example sentence
          English translation (may wrap over several lines)
      (2) ...

Outputs (data/processed/):
    lexicon.csv            one row per dictionary entry
    sentences.csv          one row per example sentence pair
    parallel_corpus.csv    sentences + lexicon senses, de-duplicated, with split
    train.csv / valid.csv / test.csv
    stats.json             dataset statistics, incl. a v1 vs v2 comparison

Usage:  python pipeline/build_dataset.py
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from pathlib import Path

import docx
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from text_norm import (ARABIC_RANGE, HAS_ARABIC, clean_english_for_mt,  # noqa: E402
                       normalize_english, normalize_khowar)

ROOT = Path(__file__).resolve().parents[1]
DOCX = ROOT / "A_Digital_Khowar-English_Dictionary_with_Audio-first_edition.docx"
V1 = ROOT / "data" / "raw" / "KH_v1.csv"
OUT = ROOT / "data" / "processed"
SEED = 42

POS_TAGS = ["n", "adj", "adv", "vi", "vt", "v", "pron", "interj", "conj", "postp",
            "prep", "num", "part", "intj", "phr", "aux", "cop", "quant", "dem"]
POS_RE = "|".join(sorted(POS_TAGS, key=len, reverse=True))
# Latin letters used by the dictionary's romanisation (incl. combining marks U+0300-036F)
ROMAN_CHARS = "a-z\\u00e0-\\u00ff\\u0100-\\u017f\\u0250-\\u02af\\u03b3\\u1e00-\\u1eff\\u0300-\\u036f'\\u2019\\-"
# A header's Latin part: romanisation [/ variant] [(n)] POS gloss
HEADER_RE = re.compile(
    rf"^\s*(?P<rom>[{ROMAN_CHARS}]+(?:\s*[{ROMAN_CHARS}]+)?(?:\s*/\s*[{ROMAN_CHARS}]+)*)"
    rf"\s+(?:\(\d\)\s*)?(?P<pos>(?:{POS_RE})(?:\s*[/,;]\s*(?:{POS_RE}))*)\.?\s+(?P<gloss>.+)$",
    re.IGNORECASE,
)
# Header without a POS tag, e.g. "rai  (1) thin mud; (2) opinion"
HEADER_NOPOS_RE = re.compile(rf"^\s*(?P<rom>[{ROMAN_CHARS}]+)\s{{2,}}(?P<gloss>\(1\).+)$")

RUN_RE = re.compile(rf"([{ARABIC_RANGE}][{ARABIC_RANGE}\s\(\)\d۰-۹\-\.،؟۔!:]*)")


def runs_of(paragraph: str):
    """Split a paragraph into ('ar', text) / ('la', text) runs."""
    pos = 0
    for m in RUN_RE.finditer(paragraph):
        if m.start() > pos:
            yield "la", paragraph[pos:m.start()]
        yield "ar", m.group(1)
        pos = m.end()
    if pos < len(paragraph):
        yield "la", paragraph[pos:]


def stream(doc_path: Path):
    """All runs of the document, merging adjacent runs of the same script."""
    out: list[list[str]] = []
    for p in docx.Document(str(doc_path)).paragraphs:
        text = p.text.replace("\t", "  ")
        # re-attach combining marks that the conversion split off ("č ̣" -> "č̣")
        text = re.sub("\\s+([\\u0300-\\u036f])", r"\1", text)
        if not text.strip():
            continue
        for kind, chunk in runs_of(text):
            # numbering like ")۱(" sits between runs – keep it with Arabic text
            if not chunk.strip():
                continue
            if kind == "la" and re.fullmatch(r"\s*\d+\s*", chunk):
                continue  # page number
            if out and out[-1][0] == kind:
                out[-1][1] += " " + chunk
            else:
                out.append([kind, chunk])
    return out


def split_senses(gloss: str) -> list[str]:
    gloss = re.sub(r"\(<[^)]*\)", "", gloss)  # etymology notes "(< Urdu)"
    parts = re.split(r"\(\d\)|;", gloss)
    senses = []
    for p in parts:
        p = re.sub(r"\([^)]*\)", "", p)  # usage notes in brackets
        p = re.sub(rf"^\s*(?:{POS_RE})\.?\s+", "", p)  # "n mad person" -> "mad person"
        p = re.sub(r"\s+", " ", p).strip(" ,.")
        if p and len(p) <= 60:
            senses.append(p)
    return senses


def parse(doc_path: Path):
    runs = stream(doc_path)
    entries, sentences = [], []
    cur = None          # current entry dict
    pending_kh = None   # Khowar example waiting for its translation
    mode = None         # "gloss" | "translation"

    def flush_sentence():
        nonlocal pending_kh
        if pending_kh is not None and pending_kh.get("en", "").strip():
            sentences.append(pending_kh)
        pending_kh = None

    i = 0
    while i < len(runs):
        kind, text = runs[i]
        if kind == "ar":
            nxt = runs[i + 1][1] if i + 1 < len(runs) and runs[i + 1][0] == "la" else ""
            # the Latin run may begin with the tail of the previous translation? no –
            # translations always precede the next Arabic run, so a header is
            # recognised only when the following Latin text starts with romanisation.
            m = HEADER_RE.match(nxt) or HEADER_NOPOS_RE.match(nxt)
            if m:
                flush_sentence()
                cur = {
                    "entry_id": len(entries) + 1,
                    "headword_raw": text.strip(),
                    "romanization": m.group("rom").strip(),
                    "pos": re.sub(r"\s*[/,;]\s*", ", ", (m.groupdict().get("pos") or "").lower()),
                    "gloss": m.group("gloss").strip(),
                }
                entries.append(cur)
                mode = "gloss"
                i += 2
                continue
            # otherwise: an example sentence
            flush_sentence()
            pending_kh = {"entry_id": cur["entry_id"] if cur else None,
                          "khowar_raw": text.strip(), "en": ""}
            mode = "translation"
        else:  # Latin run
            if mode == "gloss" and cur is not None:
                cur["gloss"] += " " + text.strip()
            elif mode == "translation" and pending_kh is not None:
                pending_kh["en"] += " " + text.strip()
        i += 1
    flush_sentence()
    return entries, sentences


def stable_bucket(key: str) -> float:
    return int(hashlib.md5(key.encode("utf8")).hexdigest()[:8], 16) / 0xFFFFFFFF


def v1_stats():
    if not V1.exists():
        return {}
    df = pd.read_csv(V1)
    en = df["English"].fillna("")
    trunc = (~en.str.strip().str.contains(r"[.?!)\"]$")) & (en.str.split().str.len() > 4)
    noise = df["Khowar"].fillna("").str.count("[ً-ٟ]").sum()
    chars = df["Khowar"].fillna("").str.len().sum()
    return {
        "rows": int(len(df)),
        "rows_with_missing_value": int(df.isna().any(axis=1).sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "english_truncated_sentences": int(trunc.sum()),
        "khowar_diacritic_noise_ratio": round(float(noise / max(chars, 1)), 4),
        "has_romanization": False,
        "has_pos": False,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    entries, sentences = parse(DOCX)

    # ---------------- lexicon ----------------
    lex = pd.DataFrame(entries)
    lex["headword"] = lex["headword_raw"].map(normalize_khowar)
    lex["gloss"] = lex["gloss"].map(normalize_english).str.strip(" ,")
    lex["senses"] = lex["gloss"].map(split_senses)
    lex = lex[lex["headword"].str.len() > 0]
    lex_out = lex[["entry_id", "headword", "romanization", "pos", "gloss", "headword_raw"]].copy()
    lex_out["senses"] = lex["senses"].map(lambda s: " | ".join(s))
    lex_out.to_csv(OUT / "lexicon.csv", index=False, encoding="utf-8")

    # ---------------- example sentences ----------------
    sen = pd.DataFrame(sentences)
    sen["english_raw"] = sen["en"].map(normalize_english)
    sen["english"] = sen["english_raw"].map(clean_english_for_mt)
    sen["khowar"] = sen["khowar_raw"].map(normalize_khowar)
    head = lex.set_index("entry_id")
    sen["headword"] = sen["entry_id"].map(head["headword"])
    sen["headword_en"] = sen["entry_id"].map(head["senses"].map(lambda s: s[0] if s else ""))

    # quality filters
    n_kh = sen["khowar"].str.split().str.len()
    n_en = sen["english"].str.split().str.len()
    ratio = (n_en / n_kh.clip(lower=1))
    arabic_letters = sen["khowar"].str.count(f"[{ARABIC_RANGE}]")
    keep = (
        (arabic_letters >= 3)
        # a translation is a full sentence: capitalised and terminated
        & sen["english"].str.match(r"^[\"'(]?[A-Z0-9]")
        & sen["english"].str.contains(r"[.?!]\"?$")
        & sen["english"].str.contains(HAS_ARABIC).eq(False)
        & ~sen["english"].str.contains(HAS_ARABIC)
        & n_kh.between(1, 40) & n_en.between(1, 50)
        & ratio.between(0.25, 6.0)
    )
    dropped = int((~keep).sum())
    sen = sen[keep].reset_index(drop=True)
    sen.insert(0, "sentence_id", range(1, len(sen) + 1))
    sen[["sentence_id", "entry_id", "headword", "headword_en", "khowar", "english",
         "english_raw", "khowar_raw"]].to_csv(OUT / "sentences.csv", index=False, encoding="utf-8")

    # ---------------- parallel corpus with leakage-free split ----------------
    rows = [{"khowar": r.khowar, "english": r.english, "type": "sentence",
             "group": r.english.lower()} for r in sen.itertuples()]
    for r in lex.itertuples():
        for s in r.senses:
            rows.append({"khowar": r.headword, "english": s, "type": "lexicon",
                         "group": s.lower()})
    par = pd.DataFrame(rows).drop_duplicates(["khowar", "english"]).reset_index(drop=True)

    # Split sentence pairs 80/10/10 by English text so that the same example that is
    # repeated under several headwords never appears in two splits.
    # Lexicon pairs always go to train (they are word-level supervision).
    rnd_split = []
    for r in par.itertuples():
        if r.type == "lexicon":
            rnd_split.append("train")
            continue
        b = stable_bucket(r.group + str(SEED))
        rnd_split.append("test" if b < 0.10 else "valid" if b < 0.20 else "train")
    par["split"] = rnd_split
    # a lexicon pair whose English equals a held-out sentence would leak – drop it
    held = set(par.loc[par.split != "train", "group"])
    par = par[~((par.type == "lexicon") & par.group.isin(held))]
    par = par.drop(columns="group").reset_index(drop=True)
    par.to_csv(OUT / "parallel_corpus.csv", index=False, encoding="utf-8")
    for s in ["train", "valid", "test"]:
        par[par.split == s].drop(columns="split").to_csv(OUT / f"{s}.csv", index=False, encoding="utf-8")

    # ---------------- statistics ----------------
    def lens(series):
        n = series.str.split().str.len()
        return {"mean": round(float(n.mean()), 2), "median": float(n.median()), "max": int(n.max())}

    sent_only = par[par.type == "sentence"]
    stats = {
        "source": DOCX.name,
        "lexicon_entries": int(len(lex_out)),
        "lexicon_with_pos": int((lex_out.pos != "").sum()),
        "pos_distribution": lex_out.pos.replace("", "unknown").value_counts().to_dict(),
        "example_sentences_parsed": int(len(sen) + dropped),
        "example_sentences_kept": int(len(sen)),
        "example_sentences_dropped_by_filters": dropped,
        "parallel_pairs_total": int(len(par)),
        "parallel_pairs_by_type": par.type.value_counts().to_dict(),
        "split_sizes": par.split.value_counts().to_dict(),
        "sentence_split_sizes": sent_only.split.value_counts().to_dict(),
        "sentence_length_tokens": {"khowar": lens(sent_only.khowar), "english": lens(sent_only.english)},
        "vocabulary_size_words": {
            "khowar": int(len(set(" ".join(par.khowar).split()))),
            "english": int(len(set(" ".join(par.english).lower().split()))),
        },
        "khowar_diacritic_noise_ratio": round(float(
            par.khowar.str.count("[ً-ٟ]").sum() / max(par.khowar.str.len().sum(), 1)), 4),
        "has_romanization": True,
        "has_pos": True,
        "v1": v1_stats(),
    }
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    random.seed(SEED)
    main()
