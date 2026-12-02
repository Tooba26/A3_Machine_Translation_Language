"""Small hyper-parameter sweep for the from-scratch Transformer (general attention).

Selection uses chrF++ on the *validation* set only; the test set is untouched.
Usage:  python pipeline/sweep.py
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import tempfile
from pathlib import Path

import sacrebleu
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train as T  # noqa: E402
from inference import EOS, PAD, BOS, load_sp  # noqa: E402
from model import ModelConfig, Seq2SeqTransformer  # noqa: E402
from text_norm import normalize_khowar  # noqa: E402

GRID = {
    "layers": [2, 3],
    "hid_dim": [256],
    "pf_dim": [512],
    "heads": [4, 8],
    "dropout": [0.1, 0.3],
    "lr": [3e-4, 1e-3],
}


def valid_chrf(ckpt_path, valid_df, sp_en, sp_kh, device):
    ck = torch.load(ckpt_path, map_location=device)
    m = Seq2SeqTransformer(ModelConfig(**ck["config"])).to(device).eval()
    m.load_state_dict(ck["state_dict"])
    hyps = []
    for s in valid_df["src"]:
        ys, _ = m.greedy(torch.tensor([sp_en.encode(s) + [EOS]], device=device))
        ids = [i for i in ys[0].tolist() if i not in (PAD, BOS)]
        ids = ids[:ids.index(EOS)] if EOS in ids else ids
        hyps.append(normalize_khowar(sp_kh.decode(ids)))
    return sacrebleu.corpus_chrf(hyps, [valid_df["khowar"].tolist()], word_order=2).score


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_df, valid_df = T.load_split("train"), T.load_split("valid")
    sp_en, sp_kh = load_sp("en"), load_sp("kh")
    tp, vp = T.encode(train_df, sp_en, sp_kh), T.encode(valid_df, sp_en, sp_kh)
    out = T.REPORT_DIR / "sweep_results.json"
    results = json.loads(out.read_text()) if out.exists() else []  # resumable
    done = {tuple(r[k] for k in GRID) for r in results}
    tmp = Path(tempfile.mkdtemp())
    keys = list(GRID)
    for values in itertools.product(*GRID.values()):
        cfg = dict(zip(keys, values))
        if tuple(values) in done:
            continue
        args = argparse.Namespace(epochs=200, patience=15, batch_size=32, label_smoothing=0.1,
                                  seed=42, save_dir=str(tmp), **cfg)
        h = T.train_one("general", args, tp, vp, sp_en, sp_kh, device)
        c = valid_chrf(tmp / "transformer_general.pt", valid_df, sp_en, sp_kh, device)
        results.append({**cfg, "valid_ppl": round(h["best_valid_ppl"], 2), "valid_chrf++": round(c, 2),
                        "best_epoch": h["best_epoch"]})
        print("SWEEP", results[-1], flush=True)
        out.write_text(json.dumps(sorted(results, key=lambda r: -r["valid_chrf++"]), indent=2))
    results.sort(key=lambda r: -r["valid_chrf++"])
    print("best:", results[0])


if __name__ == "__main__":
    main()
