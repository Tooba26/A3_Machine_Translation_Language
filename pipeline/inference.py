"""Tokenisers, checkpoint loading and translation – shared by evaluation and the API."""
from __future__ import annotations

import sys
from pathlib import Path

import sentencepiece as spm
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import ATTENTION_TYPES, ModelConfig, Seq2SeqTransformer  # noqa: E402
from text_norm import model_input_english, normalize_khowar  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "v2"
DATA_DIR = ROOT / "data" / "processed"

PAD, BOS, EOS, UNK = 0, 1, 2, 3


def train_sentencepiece(texts, prefix: Path, vocab_size: int):
    prefix.parent.mkdir(parents=True, exist_ok=True)
    tmp = prefix.with_suffix(".txt")
    tmp.write_text("\n".join(texts), encoding="utf-8")
    spm.SentencePieceTrainer.train(
        input=str(tmp), model_prefix=str(prefix), vocab_size=vocab_size,
        model_type="unigram", character_coverage=1.0,
        pad_id=PAD, bos_id=BOS, eos_id=EOS, unk_id=UNK,
        hard_vocab_limit=False, minloglevel=2,
    )
    tmp.unlink()


def load_sp(name: str) -> spm.SentencePieceProcessor:
    return spm.SentencePieceProcessor(model_file=str(MODEL_DIR / f"spm_{name}.model"))


class Translator:
    """English -> Khowar translator holding one model per attention type."""

    def __init__(self, model_dir: Path = MODEL_DIR, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.sp_en = spm.SentencePieceProcessor(model_file=str(model_dir / "spm_en.model"))
        self.sp_kh = spm.SentencePieceProcessor(model_file=str(model_dir / "spm_kh.model"))
        self.models: dict[str, Seq2SeqTransformer] = {}
        for att in ATTENTION_TYPES:
            ckpt_path = model_dir / f"transformer_{att}.pt"
            if not ckpt_path.exists():
                continue
            ckpt = torch.load(ckpt_path, map_location=self.device)
            model = Seq2SeqTransformer(ModelConfig(**ckpt["config"]))
            model.load_state_dict(ckpt["state_dict"])  # strict: fail loudly on mismatch
            self.models[att] = model.to(self.device).eval()

    def encode_src(self, text: str) -> torch.Tensor:
        ids = self.sp_en.encode(model_input_english(text))[:120] + [EOS]
        return torch.tensor([ids], device=self.device)

    def src_pieces(self, text: str) -> list[str]:
        return self.sp_en.encode(model_input_english(text), out_type=str) + ["</s>"]

    def translate(self, text: str, attention: str, beam_size: int = 5, return_attention=False):
        model = self.models[attention]
        src = self.encode_src(text)
        if beam_size > 1:
            ids, attn = model.beam(src, beam_size=beam_size)
        else:
            ys, attn = model.greedy(src)
            ids = ys[0].tolist()
        ids = [i for i in ids if i not in (PAD, BOS)]
        if EOS in ids:
            ids = ids[:ids.index(EOS)]
        out = normalize_khowar(self.sp_kh.decode(ids))
        if not return_attention:
            return out
        pieces = [self.sp_kh.id_to_piece(i) for i in ids] + ["</s>"]
        # average over heads of the last decoder cross-attention: [trg, src]
        a = attn[0].mean(0)[: len(pieces)].cpu().numpy()
        return out, pieces, self.src_pieces(text), a
