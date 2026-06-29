"""Decoder-only Transformer for autoregressive circuit / factor generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .circuit_tokenizer import CircuitTokenizer


@dataclass
class GeneratorConfig:
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 6
    max_seq_len: int = 512
    dropout: float = 0.1


class QuaSecGenerator(nn.Module):
    """Lightweight decoder-only model (~10M params at default config)."""

    def __init__(self, tokenizer: CircuitTokenizer, config: Optional[GeneratorConfig] = None):
        super().__init__()
        self.tokenizer = tokenizer
        self.config = config or GeneratorConfig()
        c = self.config
        self.token_emb = nn.Embedding(tokenizer.vocab_size, c.d_model)
        self.pos_emb = nn.Embedding(c.max_seq_len, c.d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=c.d_model,
            nhead=c.n_heads,
            dim_feedforward=4 * c.d_model,
            dropout=c.dropout,
            batch_first=True,
            activation="gelu",
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=c.n_layers)
        self.lm_head = nn.Linear(c.d_model, tokenizer.vocab_size, bias=False)
        self.lm_head.weight = self.token_emb.weight

    def forward(self, input_ids: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        bsz, seqlen = input_ids.shape
        pos = torch.arange(seqlen, device=input_ids.device).unsqueeze(0).expand(bsz, -1)
        x = self.token_emb(input_ids) + self.pos_emb(pos)
        causal = torch.triu(torch.ones(seqlen, seqlen, device=input_ids.device) * float("-inf"), diagonal=1)
        x = self.blocks(x, mask=causal, src_key_padding_mask=attn_mask)
        return self.lm_head(x)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 128,
        temperature: float = 1.0,
        top_k: int = 50,
        anchor_mask: Optional[set] = None,
    ) -> Tuple[List[int], torch.Tensor]:
        """Autoregressive sampling with optional anchor-token masking."""
        device = next(self.parameters()).device
        ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        logprobs: List[torch.Tensor] = []
        for _ in range(max_new_tokens):
            logits = self.forward(ids)[:, -1, :] / max(temperature, 1e-5)
            if anchor_mask is not None:
                logits[:, list(anchor_mask)] = float("-inf")
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            logprobs.append(torch.log(probs.gather(1, next_id) + 1e-12))
            ids = torch.cat([ids, next_id], dim=1)
            if next_id.item() == self.tokenizer.eos_id:
                break
        seq = ids[0].tolist()
        lp = torch.cat(logprobs) if logprobs else torch.zeros(0, device=device)
        return seq, lp
