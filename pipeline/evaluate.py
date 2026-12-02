"""Evaluate the trained models on the held-out test set and draw every report figure.

Metrics (sacrebleu): BLEU and chrF++ on detokenised Khowar text.
chrF++ is the primary metric: with ~1k training sentences and a morphologically
rich, inconsistently spaced target script, character n-gram overlap is far more
informative than word-level BLEU.

Baselines:
  * retrieval  – return the Khowar side of the most similar training English sentence
  * lexicon    – word-by-word dictionary lookup using the v2 lexicon

Usage:  python pipeline/evaluate.py
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import arabic_reshaper
import matplotlib
import numpy as np
import pandas as pd
import sacrebleu
import torch
from bidi.algorithm import get_display
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inference import DATA_DIR, ROOT, Translator  # noqa: E402
from model import ATTENTION_TYPES  # noqa: E402
from text_norm import model_input_english  # noqa: E402

REPORT = ROOT / "reports"
FIG = REPORT / "figures"

# ---- chart style (validated categorical slots 1-3, recessive axes) ----------
SERIES = {"general": "#2a78d6", "multiplicative": "#eb6834", "additive": "#1baf7a"}
NEUTRAL = "#9a9890"
TRANSFER = "#6250d6"  # categorical slot 7 (violet), kept apart from the three attention hues
INK, INK2, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e6e5e0"
plt.rcParams.update({
    "font.family": ["Segoe UI", "Tahoma", "DejaVu Sans"], "font.size": 10,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titleweight": "semibold", "axes.titlesize": 12, "axes.titlelocation": "left",
    "legend.frameon": False, "lines.linewidth": 2,
})


def rtl(text: str) -> str:
    """Shape + reorder Perso-Arabic text so matplotlib draws it correctly."""
    return get_display(arabic_reshaper.reshape(text))


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, dpi=160, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------- baselines
class RetrievalBaseline:
    def __init__(self, train):
        self.kh = train["khowar"].tolist()
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
        self.X = self.vec.fit_transform(train["english"].map(model_input_english))

    def __call__(self, text):
        sims = linear_kernel(self.vec.transform([model_input_english(text)]), self.X)[0]
        return self.kh[int(sims.argmax())]


class LexiconBaseline:
    def __init__(self, lexicon):
        self.map = {}
        for r in lexicon.itertuples():
            for s in str(r.senses).split(" | "):
                s = re.sub(r"^to ", "", s.strip().lower())
                for w in re.split(r",\s*", s):
                    if w and " " not in w and w not in self.map:
                        self.map[w] = r.headword

    def __call__(self, text):
        words = re.findall(r"[a-z']+", model_input_english(text))
        return " ".join(self.map[w] for w in words if w in self.map)


def score(hyps, refs):
    return {
        "bleu": round(sacrebleu.corpus_bleu(hyps, [refs]).score, 2),
        "chrf++": round(sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score, 2),
    }


# ----------------------------------------------------------------------- figures
def fig_dataset(stats):
    v1, v2 = stats["v1"], stats
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    ax = axes[0]
    labels = ["Usable sentence\npairs", "Lexicon entries\n(word + POS)", "Truncated\nEnglish rows"]
    a = [v1["rows"] - v1["english_truncated_sentences"] - v1["rows_with_missing_value"], 0,
         v1["english_truncated_sentences"]]
    b = [stats["parallel_pairs_by_type"]["sentence"], stats["lexicon_entries"], 0]
    x = np.arange(3)
    ax.bar(x - 0.2, a, 0.38, color=NEUTRAL, label="v1 (PDF line pairs)")
    ax.bar(x + 0.2, b, 0.38, color=SERIES["general"], label="v2 (structured parse)")
    for xi, (ai, bi) in enumerate(zip(a, b)):
        ax.text(xi - 0.2, ai + 15, f"{ai:,}", ha="center", fontsize=8, color=INK2)
        ax.text(xi + 0.2, bi + 15, f"{bi:,}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, labels)
    ax.set_title("Dataset v1 vs v2")
    ax.legend(loc="upper right", fontsize=8)

    sen = pd.read_csv(DATA_DIR / "sentences.csv")
    ax = axes[1]
    bins = np.arange(0, 26)
    ax.hist(sen["english"].str.split().str.len(), bins=bins, color=SERIES["general"], alpha=0.85,
            label="English", rwidth=0.9)
    ax.hist(sen["khowar"].str.split().str.len(), bins=bins, color=SERIES["multiplicative"], alpha=0.7,
            label="Khowar", rwidth=0.9)
    ax.set_title("Sentence length (words)")
    ax.set_xlabel("words per sentence")
    ax.set_ylabel("sentences")
    ax.legend(fontsize=8)

    ax = axes[2]
    pos = pd.Series(stats["pos_distribution"]).sort_values()
    pos = pd.concat([pos[pos >= 5], pd.Series({"other": pos[pos < 5].sum()})]).sort_values()
    names = {"n": "noun", "adj": "adjective", "vt": "verb (trans.)", "vi": "verb (intrans.)",
             "adv": "adverb", "pron": "pronoun", "adj, n": "adj / noun"}
    ax.barh([names.get(i, i) for i in pos.index], pos.values, color=SERIES["general"], height=0.6)
    for i, v in enumerate(pos.values):
        ax.text(v + 5, i, str(v), va="center", fontsize=8, color=INK2)
    ax.set_title("Lexicon by part of speech")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "dataset_overview.png")


def fig_noise(stats):
    fig, ax = plt.subplots(figsize=(5, 2.6))
    vals = [stats["v1"]["khowar_diacritic_noise_ratio"] * 100, stats["khowar_diacritic_noise_ratio"] * 100]
    ax.barh(["v2", "v1"], vals[::-1], color=[SERIES["general"], NEUTRAL], height=0.5)
    for i, v in enumerate(vals[::-1]):
        ax.text(v + 0.2, i, f"{v:.1f}%", va="center", fontsize=9)
    ax.set_title("Stray diacritics in Khowar text (% of characters)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(vals) * 1.25)
    save(fig, "khowar_noise.png")


def fig_curves(hist):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharex=True)
    for att in ATTENTION_TYPES:
        if att not in hist:
            continue
        h = hist[att]
        axes[0].plot(h["epoch"], h["train_loss"], color=SERIES[att], label=att)
        axes[1].plot(h["epoch"], h["valid_loss"], color=SERIES[att], label=att)
        be = h["best_epoch"]
        axes[1].plot(be, h["valid_loss"][be - 1], "o", ms=7, color=SERIES[att], mec=SURFACE, mew=2)
        axes[1].annotate(f"{h['valid_loss'][be - 1]:.2f}", (be, h["valid_loss"][be - 1]),
                         textcoords="offset points", xytext=(4, -12), fontsize=8, color=INK2)
    axes[0].set_title("Training loss (cross-entropy)")
    axes[1].set_title("Validation loss  (dot = best checkpoint)")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, "loss_curves.png")


def fig_metrics(metrics):
    rows = [("lexicon baseline", NEUTRAL, metrics["baselines"]["lexicon"]),
            ("retrieval baseline", NEUTRAL, metrics["baselines"]["retrieval"])]
    rows += [(f"{a} (from scratch)", SERIES[a], metrics["models"][a]["beam"]) for a in ATTENTION_TYPES]
    if "transfer" in metrics:
        rows.append(("NLLB-200 fine-tuned", TRANSFER, metrics["transfer"]["nllb"]))
    systems = [r[0] for r in rows]
    colors = [r[1] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.9 + 0.5 * len(rows)))
    for ax, key, title in [(axes[0], "chrf++", "chrF++ on test set (higher is better)"),
                           (axes[1], "bleu", "BLEU on test set (higher is better)")]:
        vals = [r[2][key] for r in rows]
        ax.barh(systems[::-1], vals[::-1], color=colors[::-1], height=0.6)
        for i, v in enumerate(vals[::-1]):
            ax.text(v + max(vals) * 0.01, i, f"{v:.1f}", va="center", fontsize=9)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(vals) * 1.18)
    fig.tight_layout()
    save(fig, "test_metrics.png")


def fig_attention(tr, sentence):
    for att in tr.models:
        out, trg, src, a = tr.translate(sentence, att, beam_size=5, return_attention=True)
        fig, ax = plt.subplots(figsize=(1.0 + 0.62 * len(src), 1.0 + 0.45 * len(trg)))
        ax.imshow(a, cmap="Blues", aspect="auto", vmin=0)
        ax.set_xticks(range(len(src)), [s.replace("▁", "") or "_" for s in src], rotation=45, ha="right")
        ax.set_yticks(range(len(trg)), [rtl(t.replace("▁", "")) or "_" for t in trg])
        ax.grid(False)
        ax.set_title(f"{att} attention  |  “{sentence}”", fontsize=10)
        ax.set_xlabel("English subwords (source)")
        ax.set_ylabel("Khowar subwords (generated)")
        save(fig, f"attention_{att}.png")


# -------------------------------------------------------------------------- main
def main():
    stats = json.loads((DATA_DIR / "stats.json").read_text(encoding="utf8"))
    hist = json.loads((REPORT / "training_history.json").read_text())
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    lexicon = pd.read_csv(DATA_DIR / "lexicon.csv")
    refs = test["khowar"].tolist()

    tr = Translator()
    metrics = {"test_sentences": len(test), "models": {}, "baselines": {}}
    preds = test[["english", "khowar"]].copy()

    for name, fn in [("retrieval", RetrievalBaseline(train)), ("lexicon", LexiconBaseline(lexicon))]:
        hyps = [fn(s) for s in test["english"]]
        metrics["baselines"][name] = score(hyps, refs)
        preds[f"baseline_{name}"] = hyps

    for att in ATTENTION_TYPES:
        h = hist[att]
        m = {"params_m": round(h["n_params"] / 1e6, 2), "best_epoch": h["best_epoch"],
             "epochs_run": len(h["epoch"]), "train_time_s": round(h["train_time_s"], 1),
             "s_per_epoch": round(float(np.mean(h["epoch_time_s"])), 2),
             "train_loss": round(h["train_loss"][h["best_epoch"] - 1], 3),
             "train_ppl": round(h["train_ppl"][h["best_epoch"] - 1], 2),
             "valid_loss": round(h["best_valid_loss"], 3), "valid_ppl": round(h["best_valid_ppl"], 2)}
        for mode, beam in [("greedy", 1), ("beam", 5)]:
            t0 = time.time()
            hyps = [tr.translate(s, att, beam_size=beam) for s in test["english"]]
            m[mode] = score(hyps, refs)
            m[mode]["ms_per_sentence"] = round((time.time() - t0) / len(test) * 1000, 1)
            if mode == "beam":
                preds[att] = hyps
        metrics["models"][att] = m
        print(att, m)
    print("baselines", metrics["baselines"])

    # transfer-learning model (optional: only if it has been fine-tuned locally)
    if (ROOT / "models" / "nllb-khowar" / "config.json").exists():
        from finetune_nllb import NLLBTranslator
        nt = NLLBTranslator()
        t0 = time.time()
        hyps = []
        for i in range(0, len(test), 16):
            hyps += nt.translate_batch(test["english"].iloc[i:i + 16].tolist(), beam_size=4)
        nh = json.loads((REPORT / "nllb_history.json").read_text())
        metrics["transfer"] = {"nllb": {
            **score(hyps, refs), "ms_per_sentence": round((time.time() - t0) / len(test) * 1000, 1),
            "params_m": round(nh["n_params"] / 1e6, 1), "best_epoch": nh["best_epoch"],
            "train_time_s": round(nh["train_time_s"], 1),
            "zero_shot_valid_chrf++": round(nh["zero_shot"]["valid_chrf++"], 2)}}
        preds["nllb"] = hyps
        print("nllb", metrics["transfer"]["nllb"])
        del nt
        torch.cuda.empty_cache()

    (REPORT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    preds.to_csv(REPORT / "test_predictions.csv", index=False, encoding="utf-8")

    fig_dataset(stats)
    fig_noise(stats)
    fig_curves(hist)
    fig_metrics(metrics)
    demo = test[test["english"].str.split().str.len().between(4, 7)]["english"].iloc[0]
    metrics["attention_example"] = demo
    (REPORT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    fig_attention(tr, demo)
    print("figures ->", FIG)


if __name__ == "__main__":
    main()
