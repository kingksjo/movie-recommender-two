"""Small Encoder-Decoder GRID Transformer & batched Free-Form Beam Search (PyTorch).

Architecture follows Snap's GRID handbook (Ju et al., 2025):
  - Pre-Norm Encoder-Decoder Transformer trained from scratch on offset SID tokens.
  - Encoder reads up to `max_history_items * 3` tokens (default 20 movies = 60 tokens).
  - Decoder generates 3 tokens autoregressively:
        <BOS> -> c0 -> c1 -> c2
    with cross-entropy loss across all 3 positions.
  - Free-form batched beam search (`beam_width >= 50`) runs in exactly 3 decoder steps
    and enforces structural slot ranges (`c0`, `c1`, `c2`) without restricting to
    training-seen triplets (so Day-1 cold-start addresses remain reachable!).

Note: PyTorch is imported inside this module so pure-NumPy modules (`vocab.py`,
`sequences.py`, `src/eval/rec_eval.py`) can run locally without PyTorch installed.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .vocab import SIDVocab


@dataclass(frozen=True)
class GRIDConfig:
    """Hyperparameters for the Phase 4 GRID Encoder-Decoder Transformer."""

    vocab_size: int = 771        # PAD(0), BOS(1), EOS(2), 3 x 256 offset SID tokens
    pad_id: int = 0
    bos_id: int = 1
    max_history_items: int = 20  # 20 movies = 60 encoder tokens
    d_model: int = 256
    nhead: int = 4
    num_encoder_layers: int = 4
    num_decoder_layers: int = 4
    dim_feedforward: int = 1024
    dropout: float = 0.1
    label_smoothing: float = 0.0

    @property
    def max_src_len(self) -> int:
        return self.max_history_items * 3

    @classmethod
    def preset(cls, name: str = "grid_base", vocab: SIDVocab = SIDVocab()) -> "GRIDConfig":
        if name == "smoke":
            return cls(
                vocab_size=vocab.vocab_size,
                pad_id=vocab.pad_id,
                bos_id=vocab.bos_id,
                d_model=128,
                nhead=4,
                num_encoder_layers=2,
                num_decoder_layers=2,
                dim_feedforward=512,
                dropout=0.1,
            )
        if name == "grid_base":
            return cls(
                vocab_size=vocab.vocab_size,
                pad_id=vocab.pad_id,
                bos_id=vocab.bos_id,
                d_model=256,
                nhead=4,
                num_encoder_layers=4,
                num_decoder_layers=4,
                dim_feedforward=1024,
                dropout=0.1,
            )
        if name == "grid_large":
            return cls(
                vocab_size=vocab.vocab_size,
                pad_id=vocab.pad_id,
                bos_id=vocab.bos_id,
                d_model=384,
                nhead=6,
                num_encoder_layers=6,
                num_decoder_layers=6,
                dim_feedforward=1536,
                dropout=0.1,
            )
        raise ValueError(f"Unknown GRID preset: {name!r} (expected 'smoke', 'grid_base', 'grid_large')")


class GRIDTransformer(nn.Module):
    """Small Encoder-Decoder Transformer predicting 3-token Semantic IDs <c0, c1, c2>."""

    def __init__(self, config: GRIDConfig = GRIDConfig(), vocab: SIDVocab = SIDVocab()) -> None:
        super().__init__()
        self.config = config
        self.vocab = vocab

        self.token_emb = nn.Embedding(config.vocab_size, config.d_model, padding_idx=config.pad_id)
        self.src_pos_emb = nn.Embedding(config.max_src_len, config.d_model)
        self.tgt_pos_emb = nn.Embedding(4, config.d_model)  # <BOS>, c0, c1, (c2)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.nhead,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=config.num_encoder_layers,
            norm=nn.LayerNorm(config.d_model),
            enable_nested_tensor=False,
        )

        dec_layer = nn.TransformerDecoderLayer(
            d_model=config.d_model,
            nhead=config.nhead,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            dec_layer,
            num_layers=config.num_decoder_layers,
            norm=nn.LayerNorm(config.d_model),
        )

        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        # Weight tying between token embedding and output projection (standard T5/GRID practice)
        self.lm_head.weight = self.token_emb.weight

        self.drop = nn.Dropout(config.dropout)
        self.register_buffer("_causal_mask", torch.triu(torch.ones(3, 3, dtype=torch.bool), diagonal=1), persistent=False)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.token_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.src_pos_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.tgt_pos_emb.weight, mean=0.0, std=0.02)
        if self.config.pad_id is not None:
            with torch.no_grad():
                self.token_emb.weight[self.config.pad_id].zero_()

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def encode(self, src_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode `(B, S)` offset SID token sequences.

        Returns `(memory, src_key_padding_mask)` where `src_key_padding_mask` is True on PAD.
        """
        B, S = src_tokens.shape
        pos = torch.arange(S, device=src_tokens.device).unsqueeze(0)
        x = self.drop(self.token_emb(src_tokens) + self.src_pos_emb(pos))
        pad_mask = src_tokens.eq(self.config.pad_id)
        memory = self.encoder(x, src_key_padding_mask=pad_mask)
        return memory, pad_mask

    def decode(
        self,
        tgt_in_tokens: torch.Tensor,
        memory: torch.Tensor,
        src_pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Decode `(B, T)` target prefix (`T <= 3`) -> logits `(B, T, vocab_size)`."""
        B, T = tgt_in_tokens.shape
        pos = torch.arange(T, device=tgt_in_tokens.device).unsqueeze(0)
        y = self.drop(self.token_emb(tgt_in_tokens) + self.tgt_pos_emb(pos))
        causal = self._causal_mask[:T, :T]
        h = self.decoder(
            y,
            memory,
            tgt_mask=causal,
            memory_key_padding_mask=src_pad_mask,
        )
        return self.lm_head(h)

    def forward(
        self,
        src_tokens: torch.Tensor,
        tgt_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Teacher-forced training forward pass.

        Args:
            src_tokens: `(B, S)` left-padded encoder history of offset SID tokens.
            tgt_tokens: `(B, 3)` ground-truth next-item offset tokens `[t0, t1, t2]`.

        Returns:
            `(logits, loss)` where `logits` has shape `(B, 3, vocab_size)`.
        """
        B = src_tokens.size(0)
        bos = torch.full((B, 1), self.config.bos_id, dtype=tgt_tokens.dtype, device=tgt_tokens.device)
        tgt_in = torch.cat([bos, tgt_tokens[:, :2]], dim=1)  # [<BOS>, t0, t1]

        memory, src_pad_mask = self.encode(src_tokens)
        logits = self.decode(tgt_in, memory, src_pad_mask)  # predicts [t0, t1, t2]

        loss = F.cross_entropy(
            logits.reshape(-1, self.config.vocab_size),
            tgt_tokens.reshape(-1),
            label_smoothing=self.config.label_smoothing,
        )
        return logits, loss

    @torch.no_grad()
    def generate_beam(
        self,
        src_tokens: torch.Tensor,
        beam_width: int = 50,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact 3-step Free-Form Beam Search over `<c0, c1, c2>`.

        Enforces structural slot offsets (step 0 -> c0, step 1 -> c1, step 2 -> c2)
        while allowing ALL `k_clusters^3` (16.7M) free-form combinations, including
        unseen cold-start blocks.

        Args:
            src_tokens: `(B, S)` offset SID history tensor.
            beam_width: Number of ranked `<c0, c1, c2>` beams per user (recommended >= 50).

        Returns:
            `codes`:  `(B, beam_width, 3)` raw `(c0, c1, c2)` integers in `[0 .. k-1]`.
            `scores`: `(B, beam_width)` cumulative log-probabilities, sorted descending.
        """
        self.eval()
        device = src_tokens.device
        B = src_tokens.size(0)
        K = self.vocab.k_clusters
        W = min(beam_width, K)

        memory, src_pad_mask = self.encode(src_tokens)

        # ---- Step 0: <BOS> -> top-W c0 tokens ----
        bos = torch.full((B, 1), self.config.bos_id, dtype=torch.long, device=device)
        lo0, hi0 = self.vocab.valid_range(0)
        logits0 = self.decode(bos, memory, src_pad_mask)[:, -1, lo0:hi0]  # (B, K)
        logp0 = F.log_softmax(logits0, dim=-1)
        scores0, idx0 = torch.topk(logp0, k=W, dim=-1)                    # (B, W)
        tok0 = idx0 + lo0

        # Expand memory once for W beams: (B * W, S, D)
        mem_exp = memory.unsqueeze(1).expand(B, W, -1, -1).reshape(B * W, memory.size(1), memory.size(2))
        pad_exp = src_pad_mask.unsqueeze(1).expand(B, W, -1).reshape(B * W, src_pad_mask.size(1))

        # ---- Step 1: [<BOS>, t0] -> top-W (c0, c1) pairs ----
        dec_in1 = torch.stack(
            [torch.full((B, W), self.config.bos_id, dtype=torch.long, device=device), tok0],
            dim=-1,
        ).reshape(B * W, 2)
        lo1, hi1 = self.vocab.valid_range(1)
        logits1 = self.decode(dec_in1, mem_exp, pad_exp)[:, -1, lo1:hi1]  # (B*W, K)
        logp1 = F.log_softmax(logits1, dim=-1).view(B, W, K)
        cand1 = scores0.unsqueeze(-1) + logp1                             # (B, W, K)
        scores1, flat1 = torch.topk(cand1.view(B, W * K), k=beam_width, dim=-1)
        parent1 = flat1 // K                                              # (B, beam_width)
        idx1 = flat1 % K                                                  # (B, beam_width)
        c0_after1 = torch.gather(idx0, 1, parent1)                        # (B, beam_width)
        tok0_after1 = c0_after1 + lo0
        tok1 = idx1 + lo1

        # Re-expand memory if beam_width != W
        BW = beam_width
        if BW != W:
            mem_exp = memory.unsqueeze(1).expand(B, BW, -1, -1).reshape(B * BW, memory.size(1), memory.size(2))
            pad_exp = src_pad_mask.unsqueeze(1).expand(B, BW, -1).reshape(B * BW, src_pad_mask.size(1))

        # ---- Step 2: [<BOS>, t0, t1] -> top-BW (c0, c1, c2) triplets ----
        dec_in2 = torch.stack(
            [
                torch.full((B, BW), self.config.bos_id, dtype=torch.long, device=device),
                tok0_after1,
                tok1,
            ],
            dim=-1,
        ).reshape(B * BW, 3)
        lo2, hi2 = self.vocab.valid_range(2)
        logits2 = self.decode(dec_in2, mem_exp, pad_exp)[:, -1, lo2:hi2]  # (B*BW, K)
        logp2 = F.log_softmax(logits2, dim=-1).view(B, BW, K)
        cand2 = scores1.unsqueeze(-1) + logp2                             # (B, BW, K)
        scores2, flat2 = torch.topk(cand2.view(B, BW * K), k=BW, dim=-1)
        parent2 = flat2 // K
        c2_final = flat2 % K
        c0_final = torch.gather(c0_after1, 1, parent2)
        c1_final = torch.gather(idx1, 1, parent2)

        codes = torch.stack([c0_final, c1_final, c2_final], dim=-1)       # (B, BW, 3)
        return codes, scores2
