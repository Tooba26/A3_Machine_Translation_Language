"""Train the English -> Khowar Transformer with each attention mechanism.

Usage:
    python pipeline/train.py                       # all three attention types
    python pipeline/train.py --attention additive  # just one
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inference import (BOS, DATA_DIR, EOS, MODEL_DIR, PAD, ROOT, load_sp,  # noqa: E402
                       train_sentencepiece)
from model import ATTENTION_TYPES, ModelConfig, Seq2SeqTransformer  # noqa: E402
from text_norm import model_input_english  # noqa: E402

REPORT_DIR = ROOT / "reports"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_split(name):
    df = pd.read_csv(DATA_DIR / f"{name}.csv")
    df["src"] = df["english"].map(model_input_english)
    return df


def build_tokenizers(train_df, vocab_size):
    train_sentencepiece(train_df["src"].tolist(), MODEL_DIR / "spm_en", vocab_size)
    train_sentencepiece(train_df["khowar"].tolist(), MODEL_DIR / "spm_kh", vocab_size)


def encode(df, sp_en, sp_kh, max_len=120):
    pairs = []
    for s, t in zip(df["src"], df["khowar"]):
        src = sp_en.encode(s)[: max_len - 1] + [EOS]
        trg = [BOS] + sp_kh.encode(t)[: max_len - 2] + [EOS]
        pairs.append((torch.tensor(src), torch.tensor(trg)))
    return pairs


def collate(batch):
    src, trg = zip(*batch)
    return (pad_sequence(src, batch_first=True, padding_value=PAD),
            pad_sequence(trg, batch_first=True, padding_value=PAD))


def run_epoch(model, loader, criterion, device, optimizer=None, clip=1.0):
    train = optimizer is not None
    model.train(train)
    total, tokens = 0.0, 0
    with torch.set_grad_enabled(train):
        for src, trg in loader:
            src, trg = src.to(device), trg.to(device)
            logits, _ = model(src, trg[:, :-1])
            gold = trg[:, 1:]
            loss = criterion(logits.reshape(-1, logits.size(-1)), gold.reshape(-1))
            if train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), clip)
                optimizer.step()
            n = (gold != PAD).sum().item()
            total += loss.item() * n
            tokens += n
    return total / tokens


def nll(model, loader, device):
    """Validation loss without label smoothing -> a true perplexity."""
    return run_epoch(model, loader, nn.CrossEntropyLoss(ignore_index=PAD), device)


def train_one(attention, args, train_pairs, valid_pairs, sp_en, sp_kh, device):
    set_seed(args.seed)
    cfg = ModelConfig(src_vocab=sp_en.get_piece_size(), trg_vocab=sp_kh.get_piece_size(),
                      attention=attention, hid_dim=args.hid_dim, enc_layers=args.layers,
                      dec_layers=args.layers, n_heads=args.heads, pf_dim=args.pf_dim,
                      dropout=args.dropout)
    model = Seq2SeqTransformer(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    train_loader = DataLoader(train_pairs, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    valid_loader = DataLoader(valid_pairs, batch_size=args.batch_size, collate_fn=collate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=5)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=args.label_smoothing)

    hist = {"epoch": [], "train_loss": [], "valid_loss": [], "train_ppl": [], "valid_ppl": [],
            "lr": [], "epoch_time_s": []}
    best, bad, t0 = math.inf, 0, time.time()
    print(f"\n=== {attention} attention | {n_params / 1e6:.2f}M parameters ===")
    for epoch in range(1, args.epochs + 1):
        te = time.time()
        run_epoch(model, train_loader, criterion, device, optimizer)
        tr = nll(model, train_loader, device)
        va = nll(model, valid_loader, device)
        scheduler.step(va)
        for k, v in [("epoch", epoch), ("train_loss", tr), ("valid_loss", va),
                     ("train_ppl", math.exp(tr)), ("valid_ppl", math.exp(va)),
                     ("lr", optimizer.param_groups[0]["lr"]), ("epoch_time_s", time.time() - te)]:
            hist[k].append(v)
        flag = ""
        if va < best:
            best, bad, flag = va, 0, " *"
            torch.save({"config": cfg.to_dict(), "state_dict": model.state_dict(), "epoch": epoch,
                        "valid_loss": va}, Path(args.save_dir) / f"transformer_{attention}.pt")
        else:
            bad += 1
        if epoch % 5 == 0 or flag:
            print(f"epoch {epoch:3d} | train {tr:.3f} (ppl {math.exp(tr):7.2f}) | "
                  f"valid {va:.3f} (ppl {math.exp(va):7.2f}){flag}")
        if bad >= args.patience:
            print(f"early stop at epoch {epoch}")
            break
    hist.update(best_valid_loss=best, best_valid_ppl=math.exp(best),
                best_epoch=int(np.argmin(hist["valid_loss"]) + 1),
                train_time_s=time.time() - t0, n_params=n_params, config=cfg.to_dict())
    return hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attention", default="all", choices=["all", *ATTENTION_TYPES])
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--hid_dim", type=int, default=256)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--pf_dim", type=int, default=512)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--label_smoothing", type=float, default=0.1)
    ap.add_argument("--vocab_size", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save_dir", default=str(MODEL_DIR))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)

    train_df, valid_df = load_split("train"), load_split("valid")
    # re-training a single model must reuse the tokenisers the other checkpoints use
    if args.attention == "all" or not (MODEL_DIR / "spm_kh.model").exists():
        build_tokenizers(train_df, args.vocab_size)
    sp_en, sp_kh = load_sp("en"), load_sp("kh")
    print(f"subword vocab: en={sp_en.get_piece_size()} kh={sp_kh.get_piece_size()}")
    train_pairs, valid_pairs = encode(train_df, sp_en, sp_kh), encode(valid_df, sp_en, sp_kh)

    hist_path = REPORT_DIR / "training_history.json"
    histories = json.loads(hist_path.read_text()) if hist_path.exists() else {}
    for att in ATTENTION_TYPES if args.attention == "all" else [args.attention]:
        histories[att] = train_one(att, args, train_pairs, valid_pairs, sp_en, sp_kh, device)
        hist_path.write_text(json.dumps(histories, indent=2))
    print("\nsaved", hist_path)


if __name__ == "__main__":
    main()
