"""Batched, KV-cached generation for the released text2midi model, in the attention layout it was trained with.

Why a separate generate: the decoder's MultiHeadSelfAttention splits q / k / v with `.view(b, heads, n, -1)` (no
transpose), so its "heads" are 8 contiguous blocks of the sequence's (position, head-slice) rows, each attending
causally within itself. Which rows share a block depends on the sequence length n. Training always used n = 2047
(captions' MIDI padded to 2048, minus the shifted target), but Transformer.generate re-runs the full forward on the
growing sequence, so every step uses a different layout than training (the new token sees only the last n / 8
tokens) and nothing can be cached (earlier positions' outputs change with n).

Here every step is position p of a sequence of the training length (layout_len): the rows of position p are
p * heads + c (c = 0 .. heads - 1), row r is in block r // layout_len, and attends to the rows of its block up to r.
That is exactly causal (positions after p do not affect it), so the keys / values of earlier rows are cached, and it
reproduces what the model computed at position p in training (up to the tokens after p, which it never saw).

Other choices, to stay close to training:
- positional encoding: PositionalEncoding indexes its table by batch index under batch_first, so in training each
  token of batch element i got pe[i] (no position information along the sequence); Transformer.generate uses pe[0]
  (batch of 1), as does every sample here.
- the caption's T5 encoding is computed once; its cross-attention keys / values are cached per layer. Padding in a
  batch of captions is masked out of the cross-attention (in training it was attended), so each sample is generated
  as it would be alone.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from tqdm import tqdm

from text2midi.transformer_model import Transformer

TRAINING_LAYOUT_LEN = 2047  # decoder input length in training: decoder_max_sequence_length (2048) - 1
PAD_ID, BOS_ID, EOS_ID = 0, 1, 2


def _filter_logits(logits: torch.Tensor, top_k: int, top_p: float) -> torch.Tensor:
    if top_k > 0:
        kth = torch.topk(logits, min(top_k, logits.size(-1)), dim=-1).values[..., -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p < 1.0:
        sorted_logits, idx = torch.sort(logits, descending=True, dim=-1)
        probs = sorted_logits.softmax(-1)
        # drop a token when the mass before it already reaches top_p (the top token is always kept)
        drop = probs.cumsum(-1) - probs >= top_p
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, idx, sorted_logits)
    return logits


class CachedDecoder:
    """Incremental decoding state for one batch: self-attention keys / values per layer (as flat rows of
    head-slices), and the caption's cross-attention keys / values."""

    def __init__(self, model: Transformer, memory: torch.Tensor, memory_pad: torch.Tensor, max_positions: int,
                 layout_len: int = TRAINING_LAYOUT_LEN):
        if model.use_moe:
            raise NotImplementedError("MoE decoder layers are not supported")
        self.model = model
        self.layers = model.decoder.layers
        self.h = model.nhead
        self.d = model.d_model // self.h
        self.layout_len = layout_len
        B = memory.size(0)
        dev, dt = memory.device, memory.dtype
        rows = max_positions * self.h
        self.k = [torch.zeros(B, rows, self.d, device=dev, dtype=dt) for _ in self.layers]
        self.v = [torch.zeros(B, rows, self.d, device=dev, dtype=dt) for _ in self.layers]
        # cross-attention: standard multi-head attention (nn.MultiheadAttention), keys / values computed once
        self.mem_kv = []
        for layer in self.layers:
            mha = layer.multihead_attn
            E = mha.embed_dim
            w, b = mha.in_proj_weight, mha.in_proj_bias
            k = F.linear(memory, w[E:2 * E], None if b is None else b[E:2 * E])
            v = F.linear(memory, w[2 * E:], None if b is None else b[2 * E:])
            split = lambda t: t.view(B, -1, mha.num_heads, E // mha.num_heads).transpose(1, 2)
            self.mem_kv.append((split(k), split(v)))
        # (B, 1, 1, S) boolean: True = attend
        self.mem_mask = (~memory_pad)[:, None, None, :]
        self.pe0 = model.pos_encoder.pe[0, 0]  # (d_model,)

    def _self_attn(self, i: int, attn, x: torch.Tensor, p: int) -> torch.Tensor:
        B = x.size(0)
        q, k, v = torch.chunk(attn.to_qkv(x), chunks=3, dim=-1)        # each (B, 1, h * d)
        q, k, v = (t.reshape(B, self.h, self.d) for t in (q, k, v))     # rows p * h + c, c = 0 .. h - 1
        r0 = p * self.h
        self.k[i][:, r0:r0 + self.h] = k
        self.v[i][:, r0:r0 + self.h] = v
        out = torch.empty_like(q)
        L = self.layout_len
        c = 0
        while c < self.h:  # the rows of position p fall in at most two blocks (a position can straddle a boundary)
            r = r0 + c
            start = (r // L) * L
            c_end = min(self.h, (start + L) - r0)                      # rows of this position in the same block
            last = r0 + c_end                                          # exclusive
            keys, vals = self.k[i][:, start:last], self.v[i][:, start:last]
            # query row r0 + j (c <= j < c_end) attends to flat rows start .. r0 + j
            key_rows = torch.arange(start, last, device=x.device)
            q_rows = torch.arange(r0 + c, last, device=x.device)
            mask = key_rows[None, :] <= q_rows[:, None]                # (m, T)
            o = F.scaled_dot_product_attention(q[:, None, c:c_end], keys[:, None], vals[:, None], attn_mask=mask)
            out[:, c:c_end] = o[:, 0]
            c = c_end
        return attn.to_out(out.reshape(B, 1, self.h * self.d))

    def _cross_attn(self, i: int, mha, x: torch.Tensor) -> torch.Tensor:
        B, E = x.size(0), mha.embed_dim
        w, b = mha.in_proj_weight, mha.in_proj_bias
        q = F.linear(x, w[:E], None if b is None else b[:E])
        q = q.view(B, 1, mha.num_heads, E // mha.num_heads).transpose(1, 2)
        k, v = self.mem_kv[i]
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=self.mem_mask)
        return mha.out_proj(o.transpose(1, 2).reshape(B, 1, E))

    @torch.no_grad()
    def step(self, tokens: torch.Tensor, p: int) -> torch.Tensor:
        """Feed the tokens (B,) at position p; returns the logits (B, vocab) for position p + 1."""
        m = self.model
        x = m.input_emb(tokens[:, None]) * math.sqrt(m.d_model) + self.pe0
        for i, layer in enumerate(self.layers):
            if layer.norm_first:
                x = x + self._self_attn(i, layer.self_attn, layer.norm1(x), p)
                x = x + self._cross_attn(i, layer.multihead_attn, layer.norm2(x))
                x = x + layer._ff_block(layer.norm3(x))
            else:
                x = layer.norm1(x + self._self_attn(i, layer.self_attn, x, p))
                x = layer.norm2(x + self._cross_attn(i, layer.multihead_attn, x))
                x = layer.norm3(x + layer._ff_block(x))
        if m.decoder.norm is not None:
            x = m.decoder.norm(x)
        return m.projection(x[:, 0])


@torch.no_grad()
def encode_captions(model: Transformer, text_tokenizer, captions: list[str]):
    """T5 encoding of the captions: (memory (B, S, d_model), padding mask (B, S), True = padding)."""
    device = next(model.parameters()).device
    inputs = text_tokenizer(captions, return_tensors="pt", padding=True, truncation=True)
    ids, att = inputs.input_ids.to(device), inputs.attention_mask.to(device)
    memory = model.encoder(ids, attention_mask=att).last_hidden_state
    return memory, att == 0


@torch.no_grad()
def generate(model: Transformer, text_tokenizer, captions: str | list[str], num_samples: int = 1,
             max_len: int = 2000, temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0,
             seed: int | None = None, prefix: list[int] | None = None, stop_at_eos: bool = True,
             layout_len: int = TRAINING_LAYOUT_LEN, progress: bool = True) -> list[list[int]]:
    """Generate MIDI token sequences for one or more captions, num_samples each, in one batch.

    Returns one list of token ids per sample (captions in order, num_samples consecutive samples each), without
    the BOS token and cut before EOS. Decode one with the REMI tokenizer (text2midi.pretrained.load_midi_tokenizer):
    midi_tokenizer.decode(ids).

    max_len: tokens to generate after BOS (and prefix); the total is capped at layout_len, the longest sequence the
    model was trained on. prefix: token ids to continue from (after BOS). Sampling: temperature, then top_k / top_p
    (0 / 1.0 = off). seed: for reproducibility (a torch.Generator on the model's device, or the CPU for MPS).
    stop_at_eos: stop when every sample has produced EOS.
    """
    if isinstance(captions, str):
        captions = [captions]
    captions = [c for c in captions for _ in range(num_samples)]
    model.eval()
    device = next(model.parameters()).device
    memory, pad = encode_captions(model, text_tokenizer, captions)
    B = len(captions)
    prompt = [BOS_ID] + list(prefix or [])
    total = min(len(prompt) + max_len, layout_len)
    if len(prompt) >= total:
        raise ValueError(f"the prefix leaves no room to generate within layout_len={layout_len}")
    state = CachedDecoder(model, memory, pad, total, layout_len)
    gen = None
    if seed is not None:
        gen = torch.Generator(device="cpu" if device.type == "mps" else device).manual_seed(seed)

    out = torch.full((B, total), PAD_ID, dtype=torch.long, device=device)
    out[:, :len(prompt)] = torch.tensor(prompt, device=device)
    done = torch.zeros(B, dtype=torch.bool, device=device)
    for p in tqdm(range(total - 1), disable=not progress):
        logits = state.step(out[:, p], p)
        if p + 1 < len(prompt):
            continue                                   # still feeding the prefix
        logits = _filter_logits(logits / temperature, top_k, top_p)
        probs = logits.softmax(-1)
        nxt = torch.multinomial(probs.cpu() if gen is not None and gen.device.type == "cpu" else probs, 1,
                                generator=gen).to(device)[:, 0]
        nxt = torch.where(done, torch.full_like(nxt, PAD_ID), nxt)
        out[:, p + 1] = nxt
        done |= nxt == EOS_ID
        if stop_at_eos and bool(done.all()):
            out = out[:, :p + 2]
            break

    result = []
    for row in out.tolist():
        row = row[1:]
        if EOS_ID in row:
            row = row[:row.index(EOS_ID)]
        result.append(row)
    return result
