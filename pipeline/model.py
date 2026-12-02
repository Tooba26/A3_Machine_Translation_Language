"""Seq2Seq Transformer with three interchangeable attention scoring functions.

For a query vector s (decoder / current position) and key vector h:

    general         e = s . h / sqrt(d)                  (scaled dot product)
    multiplicative  e = s . (W h) / sqrt(d)               (Luong "general")
    additive        e = v . tanh(W1 h + W2 s)             (Bahdanau)

The chosen scoring function is used by *every* attention block in the model
(encoder self-attention, decoder self-attention and encoder-decoder attention),
so the three variants are genuinely different networks.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn

ATTENTION_TYPES = ("general", "multiplicative", "additive")


@dataclass
class ModelConfig:
    src_vocab: int
    trg_vocab: int
    attention: str = "general"
    hid_dim: int = 256
    enc_layers: int = 3
    dec_layers: int = 3
    n_heads: int = 8
    pf_dim: int = 512
    dropout: float = 0.3
    max_len: int = 128
    pad_idx: int = 0
    bos_idx: int = 1
    eos_idx: int = 2

    def to_dict(self):
        return asdict(self)


class MultiHeadAttention(nn.Module):
    def __init__(self, hid_dim: int, n_heads: int, dropout: float, attention: str):
        super().__init__()
        assert hid_dim % n_heads == 0
        assert attention in ATTENTION_TYPES, attention
        self.h, self.d = n_heads, hid_dim // n_heads
        self.attention = attention
        self.fc_q = nn.Linear(hid_dim, hid_dim)
        self.fc_k = nn.Linear(hid_dim, hid_dim)
        self.fc_v = nn.Linear(hid_dim, hid_dim)
        self.fc_o = nn.Linear(hid_dim, hid_dim)
        self.drop = nn.Dropout(dropout)
        if attention == "multiplicative":
            self.W = nn.Linear(self.d, self.d, bias=False)
        elif attention == "additive":
            self.W1 = nn.Linear(self.d, self.d, bias=False)
            self.W2 = nn.Linear(self.d, self.d)
            self.v = nn.Linear(self.d, 1, bias=False)

    def scores(self, Q, K):
        # Q: [B, h, q, d]  K: [B, h, k, d]  ->  [B, h, q, k]
        if self.attention == "general":
            return Q @ K.transpose(-1, -2) / math.sqrt(self.d)
        if self.attention == "multiplicative":
            return Q @ self.W(K).transpose(-1, -2) / math.sqrt(self.d)
        # additive
        return self.v(torch.tanh(self.W1(K).unsqueeze(2) + self.W2(Q).unsqueeze(3))).squeeze(-1)

    def forward(self, query, key, value, mask=None):
        B = query.size(0)

        def split(x):
            return x.view(B, -1, self.h, self.d).transpose(1, 2)

        Q, K, V = split(self.fc_q(query)), split(self.fc_k(key)), split(self.fc_v(value))
        energy = self.scores(Q, K)
        if mask is not None:
            energy = energy.masked_fill(~mask, torch.finfo(energy.dtype).min)
        attn = torch.softmax(energy, dim=-1)
        x = (self.drop(attn) @ V).transpose(1, 2).contiguous().view(B, -1, self.h * self.d)
        return self.fc_o(x), attn


class FeedForward(nn.Module):
    def __init__(self, hid_dim, pf_dim, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(hid_dim, pf_dim), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(pf_dim, hid_dim))

    def forward(self, x):
        return self.net(x)


class EncoderLayer(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.self_attn = MultiHeadAttention(c.hid_dim, c.n_heads, c.dropout, c.attention)
        self.ff = FeedForward(c.hid_dim, c.pf_dim, c.dropout)
        self.ln1, self.ln2 = nn.LayerNorm(c.hid_dim), nn.LayerNorm(c.hid_dim)
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x, mask):
        x = self.ln1(x + self.drop(self.self_attn(x, x, x, mask)[0]))
        return self.ln2(x + self.drop(self.ff(x)))


class DecoderLayer(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.self_attn = MultiHeadAttention(c.hid_dim, c.n_heads, c.dropout, c.attention)
        self.cross_attn = MultiHeadAttention(c.hid_dim, c.n_heads, c.dropout, c.attention)
        self.ff = FeedForward(c.hid_dim, c.pf_dim, c.dropout)
        self.ln1, self.ln2, self.ln3 = (nn.LayerNorm(c.hid_dim) for _ in range(3))
        self.drop = nn.Dropout(c.dropout)

    def forward(self, y, enc, trg_mask, src_mask):
        y = self.ln1(y + self.drop(self.self_attn(y, y, y, trg_mask)[0]))
        _y, attn = self.cross_attn(y, enc, enc, src_mask)
        y = self.ln2(y + self.drop(_y))
        return self.ln3(y + self.drop(self.ff(y))), attn


class Seq2SeqTransformer(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.cfg = c
        self.src_tok = nn.Embedding(c.src_vocab, c.hid_dim, padding_idx=c.pad_idx)
        self.trg_tok = nn.Embedding(c.trg_vocab, c.hid_dim, padding_idx=c.pad_idx)
        self.src_pos = nn.Embedding(c.max_len, c.hid_dim)
        self.trg_pos = nn.Embedding(c.max_len, c.hid_dim)
        self.enc = nn.ModuleList(EncoderLayer(c) for _ in range(c.enc_layers))
        self.dec = nn.ModuleList(DecoderLayer(c) for _ in range(c.dec_layers))
        self.out = nn.Linear(c.hid_dim, c.trg_vocab)
        self.drop = nn.Dropout(c.dropout)
        self.scale = math.sqrt(c.hid_dim)
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    # masks are True where attention is allowed
    def src_mask(self, src):
        return (src != self.cfg.pad_idx)[:, None, None, :]

    def trg_mask(self, trg):
        L = trg.size(1)
        causal = torch.tril(torch.ones(L, L, dtype=torch.bool, device=trg.device))
        return (trg != self.cfg.pad_idx)[:, None, None, :] & causal[None, None]

    def _embed(self, tok, pos_emb, x):
        pos = torch.arange(x.size(1), device=x.device)[None]
        return self.drop(tok(x) * self.scale + pos_emb(pos))

    def encode(self, src):
        m = self.src_mask(src)
        x = self._embed(self.src_tok, self.src_pos, src)
        for layer in self.enc:
            x = layer(x, m)
        return x, m

    def decode(self, trg, enc, src_mask):
        y = self._embed(self.trg_tok, self.trg_pos, trg)
        tm = self.trg_mask(trg)
        attn = None
        for layer in self.dec:
            y, attn = layer(y, enc, tm, src_mask)
        return self.out(y), attn

    def forward(self, src, trg):
        enc, m = self.encode(src)
        return self.decode(trg, enc, m)

    # ------------------------------------------------------------------ decoding
    @torch.no_grad()
    def greedy(self, src, max_len=60):
        enc, m = self.encode(src)
        ys = torch.full((src.size(0), 1), self.cfg.bos_idx, dtype=torch.long, device=src.device)
        done = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
        attn = None
        for _ in range(max_len):
            logits, attn = self.decode(ys, enc, m)
            nxt = logits[:, -1].argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, self.cfg.pad_idx), nxt)
            ys = torch.cat([ys, nxt[:, None]], 1)
            done |= nxt == self.cfg.eos_idx
            if done.all():
                break
        return ys, attn

    @torch.no_grad()
    def beam(self, src, beam_size=5, max_len=60, length_penalty=0.7, no_repeat_ngram=2):
        """Beam search for a single sentence (src: [1, S])."""
        enc, m = self.encode(src)
        beams = [([self.cfg.bos_idx], 0.0)]
        finished = []
        for _ in range(max_len):
            cand = []
            ys = torch.tensor([b[0] for b in beams], device=src.device)
            logits, _ = self.decode(ys, enc.expand(len(beams), -1, -1), m.expand(len(beams), -1, -1, -1))
            logp = torch.log_softmax(logits[:, -1], -1)
            for (seq, score), lp in zip(beams, logp):
                if no_repeat_ngram and len(seq) >= no_repeat_ngram:
                    prefix = tuple(seq[-(no_repeat_ngram - 1):])
                    for i in range(len(seq) - no_repeat_ngram + 1):
                        if tuple(seq[i:i + no_repeat_ngram - 1]) == prefix:
                            lp[seq[i + no_repeat_ngram - 1]] = -1e9
                top = torch.topk(lp, beam_size)
                for v, i in zip(top.values.tolist(), top.indices.tolist()):
                    cand.append((seq + [i], score + v))
            cand.sort(key=lambda x: x[1], reverse=True)
            beams = []
            for seq, score in cand:
                if seq[-1] == self.cfg.eos_idx:
                    finished.append((seq, score / (len(seq) ** length_penalty)))
                else:
                    beams.append((seq, score))
                if len(beams) == beam_size:
                    break
            if len(finished) >= beam_size or not beams:
                break
        if not finished:
            finished = [(s, sc / (len(s) ** length_penalty)) for s, sc in beams]
        best = max(finished, key=lambda x: x[1])[0]
        ys = torch.tensor([best], device=src.device)
        _, attn = self.decode(ys, enc, m)
        return best, attn
