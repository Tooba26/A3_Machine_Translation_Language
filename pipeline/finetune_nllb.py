"""Transfer learning: fine-tune NLLB-200 (distilled, 600M) for English -> Khowar.

NLLB has no Khowar, so the Urdu language code (urd_Arab) is reused for the target:
Khowar is written in the same Perso-Arabic script and shares many loanwords with
Urdu, which is what the pre-trained decoder can transfer.

NLLB's tokenizer has no pieces for four Khowar-specific letters, so they are mapped
reversibly onto Pashto/Sindhi letters that NLLB knows and that never occur in the
corpus (see KH2NLLB), and mapped back after decoding.

Fits a 6 GB GPU: fp32 master weights with bf16 autocast, the 256k x 1024 shared
embedding table frozen (262M of 615M parameters), Adafactor (factored second
moments, no momentum) and gradient checkpointing. The final model is saved in bf16.

Usage:  python pipeline/finetune_nllb.py [--epochs 10]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import pandas as pd
import sacrebleu
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from transformers.optimization import Adafactor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inference import DATA_DIR, ROOT  # noqa: E402
from text_norm import clean_english_for_mt, normalize_khowar  # noqa: E402

BASE = "facebook/nllb-200-distilled-600M"
OUT_DIR = ROOT / "models" / "nllb-khowar"
SRC_LANG, TGT_LANG = "eng_Latn", "urd_Arab"

KH2NLLB = str.maketrans({"ݯ": "ڇ", "ݰ": "ښ", "ݱ": "ږ", "ݮ": "ڃ"})
NLLB2KH = str.maketrans({v: k for k, v in {"ݯ": "ڇ", "ݰ": "ښ",
                                            "ݱ": "ږ", "ݮ": "ڃ"}.items()})


def to_nllb(kh: str) -> str:
    return kh.translate(KH2NLLB)


def from_nllb(text: str) -> str:
    return normalize_khowar(text.translate(NLLB2KH))


class NLLBTranslator:
    def __init__(self, path: Path = OUT_DIR, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(path, src_lang=SRC_LANG, tgt_lang=TGT_LANG)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(path, torch_dtype=dtype).to(self.device).eval()
        self.bos = self.tok.convert_tokens_to_ids(TGT_LANG)

    @torch.no_grad()
    def translate_batch(self, texts, beam_size=4, max_new_tokens=64):
        enc = self.tok([clean_english_for_mt(t) for t in texts], return_tensors="pt", padding=True).to(self.device)
        out = self.model.generate(**enc, forced_bos_token_id=self.bos, num_beams=beam_size,
                                  max_new_tokens=max_new_tokens, no_repeat_ngram_size=3)
        return [from_nllb(t) for t in self.tok.batch_decode(out, skip_special_tokens=True)]

    def translate(self, text, beam_size=4):
        return self.translate_batch([text], beam_size=beam_size)[0]


def batches(df, size, shuffle):
    idx = list(range(len(df)))
    if shuffle:
        random.shuffle(idx)
    for i in range(0, len(idx), size):
        yield df.iloc[idx[i:i + size]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(BASE, src_lang=SRC_LANG, tgt_lang=TGT_LANG)
    model = AutoModelForSeq2SeqLM.from_pretrained(BASE).to(device)
    model.model.shared.weight.requires_grad_(False)  # tied with lm_head
    # frozen embeddings -> checkpointed layers would see no input requiring grad and
    # receive no gradient; non-reentrant checkpointing (plus input grads) avoids that
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    opt = Adafactor([p for p in model.parameters() if p.requires_grad], lr=args.lr, scale_parameter=False, relative_step=False,
                    warmup_init=False, beta1=None, weight_decay=0.0)

    train = pd.read_csv(DATA_DIR / "train.csv")
    valid = pd.read_csv(DATA_DIR / "valid.csv")
    train["src"] = train["english"].map(clean_english_for_mt)
    train["tgt"] = train["khowar"].map(to_nllb)

    def valid_scores():
        model.eval()
        model.config.use_cache = True
        bos = tok.convert_tokens_to_ids(TGT_LANG)
        hyps, losses = [], []
        with torch.no_grad():
            for b in batches(valid, 32, False):
                enc = tok(b["english"].map(clean_english_for_mt).tolist(), text_target=b["khowar"].map(to_nllb).tolist(),
                          return_tensors="pt", padding=True, truncation=True, max_length=96).to(device)
                enc["labels"][enc["labels"] == tok.pad_token_id] = -100
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    losses.append(model(**enc).loss.item())
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    gen = model.generate(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                                         forced_bos_token_id=bos, num_beams=4, max_new_tokens=64, no_repeat_ngram_size=3)
                hyps += [from_nllb(t) for t in tok.batch_decode(gen, skip_special_tokens=True)]
        model.config.use_cache = False
        refs = valid["khowar"].tolist()
        return (sum(losses) / len(losses), sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score,
                sacrebleu.corpus_bleu(hyps, [refs]).score)

    hist = {"epoch": [], "train_loss": [], "valid_loss": [], "valid_chrf++": [], "valid_bleu": [], "epoch_time_s": []}
    vl, vc, vb = valid_scores()
    print(f"zero-shot  valid loss {vl:.3f} chrF++ {vc:.2f} BLEU {vb:.2f}", flush=True)
    hist["zero_shot"] = {"valid_loss": vl, "valid_chrf++": vc, "valid_bleu": vb}
    best, bad, t0 = -1.0, 0, time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        te, tot, n = time.time(), 0.0, 0
        for b in batches(train, args.batch_size, True):
            enc = tok(b["src"].tolist(), text_target=b["tgt"].tolist(), return_tensors="pt",
                      padding=True, truncation=True, max_length=96).to(device)
            enc["labels"][enc["labels"] == tok.pad_token_id] = -100
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**enc).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            tot, n = tot + loss.item(), n + 1
        vl, vc, vb = valid_scores()
        for k, v in [("epoch", epoch), ("train_loss", tot / n), ("valid_loss", vl), ("valid_chrf++", vc),
                     ("valid_bleu", vb), ("epoch_time_s", time.time() - te)]:
            hist[k].append(v)
        flag = ""
        if vc > best:
            best, bad, flag = vc, 0, " *"
            model.save_pretrained(OUT_DIR, safe_serialization=True)
            tok.save_pretrained(OUT_DIR)
        else:
            bad += 1
        print(f"epoch {epoch:2d} | train {tot / n:.3f} | valid loss {vl:.3f} (ppl {math.exp(vl):.1f}) "
              f"chrF++ {vc:.2f} BLEU {vb:.2f}{flag}", flush=True)
        if bad >= args.patience:
            print("early stop")
            break
    # store the best checkpoint in bf16 (1.2 GB instead of 2.4 GB)
    del model, opt
    torch.cuda.empty_cache()
    best_model = AutoModelForSeq2SeqLM.from_pretrained(OUT_DIR, torch_dtype=torch.bfloat16)
    best_model.save_pretrained(OUT_DIR, safe_serialization=True)
    hist.update(best_valid_chrf=best, train_time_s=time.time() - t0,
                best_epoch=int(max(range(len(hist["valid_chrf++"])), key=lambda i: hist["valid_chrf++"][i]) + 1),
                n_params=sum(p.numel() for p in best_model.parameters()))
    (ROOT / "reports" / "nllb_history.json").write_text(json.dumps(hist, indent=2))


if __name__ == "__main__":
    main()
