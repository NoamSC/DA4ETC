# Transformer-encoder backbone for encrypted-traffic classification (ETC) on the
# CESNET-TLS packet-sequence METADATA only -- packet SIZE, DIRECTION and
# INTER-ARRIVAL TIME (the PPI sequence), optionally + the 44 flow statistics as an
# extra token. NO raw packet bytes / payload are used (this is the whole point:
# unlike ET-BERT and payload transformers, ours is metadata-only).
#
# This is the ATTENTION / self-attention backbone family for the MEDIC
# model-agnosticism experiment, added alongside the two sibling backbones:
#   - FS-Net  (RNN,  models/fsnet_etc.py)
#   - Deep Fingerprinting DF (1D-CNN, models/df_etc.py)
#   - the multimodal Conv1d/MLP (models/multimodal_cesnet.py, our deployed backbone).
# Showing the SAME MEDIC detect+repair maintenance recovers drift on a compact
# Transformer ENCODER demonstrates the method is model-agnostic across a THIRD,
# CITED mainstream ETC architecture family.
#
# The Transformer is one of the "six mainstream DL models: CNN, SDAE, LSTM, DF,
# FS-Net, Transformer" enumerated in the encrypted-traffic robustness literature we
# review, and ARES (Deng, Yin, Liu, Zhao, Li, Xu, Xu, Wu, "ARES: Robust Multi-tab
# Website Fingerprinting Attacks in the Wild," IEEE S&P 2023) is a named,
# Transformer-based traffic/WF classifier (its Trans-WF per-site classifiers are
# Transformer encoders over traffic segments). We realize a faithful, metadata-only
# Transformer ETC classifier in that family and cite it accordingly
# (`deng2023ares` in paper/litrature/SUMMARIES.md).
#
# forward() returns a dict {'class_preds', 'features', 'domain_preds'} EXACTLY like
# Multimodal_CESNET so the shared inference / repair pipeline works unchanged:
#   - 'features' is the ~d_model-d embedding (the pooled [CLS]/mean representation);
#   - 'class_preds' is the linear classifier's logits over the 180 apps.

import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Standard fixed sinusoidal positional encoding over the packet-position axis.

    x is (B, T, d_model); we add PE[:T] to it. T is small (<=30 packets) so a fixed
    encoding is plenty and keeps the model parameter-light."""

    def __init__(self, d_model: int, max_len: int = 64):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class Attn_ETC(nn.Module):
    """Compact Transformer ENCODER over the PPI packet-metadata sequence.

    Input contract mirrors Multimodal_CESNET.forward: a (ppi, flowstats) pair, with
      ppi:       (B, ppi_input_channels=3, seq_len=30)  -- (size, dir, IAT) per packet
      flowstats: (B, flowstats_input_size=44)           -- optional extra token

    Pipeline:
      1. transpose ppi -> (B, T, C); linear-project each packet's C features to
         d_model, add sinusoidal positional encoding;
      2. prepend a learned [CLS] token; optionally append a flowstats token
         (a linear projection of the 44-d flow-stat vector) so the encoder can
         attend to flow-level context;
      3. run N Transformer encoder layers (pre-norm, GELU);
      4. read the [CLS] position -> LayerNorm+Dropout -> the EMBEDDING (d_model);
      5. linear classifier over num_classes on top of the embedding.

    'features' == the embedding; 'class_preds' == the logits. domain_preds is always
    None (no DANN head here; the maintenance claim is repair, not alignment)."""

    def __init__(
        self,
        num_classes: int,
        flowstats_input_size: int = 44,
        ppi_input_channels: int = 3,
        seq_len: int = 30,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 4,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        use_flowstats_token: bool = True,
        pool: str = "cls",  # "cls" or "mean"
    ):
        super().__init__()
        assert pool in ("cls", "mean")
        self.num_classes = num_classes
        self.flowstats_input_size = flowstats_input_size
        self.ppi_input_channels = ppi_input_channels
        self.seq_len = seq_len
        self.d_model = d_model
        self.use_flowstats_token = use_flowstats_token
        self.pool = pool

        # Per-packet feature projection (size, dir, IAT) -> d_model.
        self.packet_proj = nn.Linear(ppi_input_channels, d_model)
        self.pos_enc = PositionalEncoding(d_model, max_len=seq_len + 2)

        # Learned [CLS] token.
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_token, std=0.02)

        # Optional flowstats token: project the 44-d flow-stat vector to d_model.
        if use_flowstats_token:
            self.flowstats_proj = nn.Linear(flowstats_input_size, d_model)

        self.input_dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,  # pre-norm: more stable for a from-scratch small model
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Embedding read-out: LayerNorm + Dropout on the pooled representation.
        self.embed_norm = nn.LayerNorm(d_model)
        self.embed_dropout = nn.Dropout(dropout)

        # Linear classification head over the embedding (feature dim == d_model).
        self.classifier = nn.Linear(d_model, num_classes)

        # DANN slot kept for forward() dict parity; unused here.
        self.grl = None
        self.domain_classifier = None
        self.lambda_rgl = 0.0
        self.epoch = 0

    # ---- diagnostics API parity with Multimodal_CESNET ------------------------
    def set_epoch(self, epoch: int):
        """Present for trainer parity (GRL scheduling). No-op: no domain head."""
        self.epoch = epoch

    def get_grad_norms(self) -> dict:
        def compute_norm(parameters):
            total = 0.0
            for p in parameters:
                if p.grad is not None:
                    total += p.grad.data.norm(2).item() ** 2
            return total ** 0.5

        feature_params = (
            list(self.packet_proj.parameters())
            + list(self.encoder.parameters())
            + list(self.embed_norm.parameters())
            + [self.cls_token]
        )
        if self.use_flowstats_token:
            feature_params += list(self.flowstats_proj.parameters())
        return {
            "feature_extractor": compute_norm(feature_params),
            "class_predictor": compute_norm(self.classifier.parameters()),
        }

    # ---- forward --------------------------------------------------------------
    def forward_features(self, ppi, flowstats):
        # ppi: (B, C, T) -> (B, T, C)
        x = ppi.transpose(1, 2)
        # Key-padding mask: a padded packet position has all-zero (size, dir, IAT).
        # (Padding value is 0 in the dataloader; DIR==0 marks no packet.)
        pad_mask = (ppi.abs().sum(dim=1) == 0)  # (B, T) True where padded

        h = self.packet_proj(x)                 # (B, T, d_model)
        B = h.size(0)
        tokens = [self.cls_token.expand(B, -1, -1), h]
        # mask columns: CLS never masked (False); packets per pad_mask.
        mask_cols = [torch.zeros(B, 1, dtype=torch.bool, device=ppi.device), pad_mask]

        if self.use_flowstats_token:
            fs_tok = self.flowstats_proj(flowstats).unsqueeze(1)  # (B, 1, d_model)
            tokens.append(fs_tok)
            mask_cols.append(
                torch.zeros(B, 1, dtype=torch.bool, device=ppi.device)
            )

        seq = torch.cat(tokens, dim=1)          # (B, L, d_model)
        key_padding_mask = torch.cat(mask_cols, dim=1)  # (B, L)

        seq = self.pos_enc(seq)
        seq = self.input_dropout(seq)
        enc = self.encoder(seq, src_key_padding_mask=key_padding_mask)  # (B, L, d)

        if self.pool == "cls":
            pooled = enc[:, 0]                   # [CLS] position
        else:
            # masked mean over non-padded positions (incl. CLS + flowstats token).
            keep = (~key_padding_mask).float().unsqueeze(-1)  # (B, L, 1)
            pooled = (enc * keep).sum(1) / keep.sum(1).clamp(min=1.0)

        feats = self.embed_dropout(self.embed_norm(pooled))
        return feats

    def forward_head(self, x):
        return self.classifier(x)

    def forward(self, *x: tuple) -> dict:
        if len(x) == 1:
            x = x[0]
        ppi, flowstats = x
        assert ppi.shape[1] == self.ppi_input_channels and ppi.shape[2] == self.seq_len, (
            f"PPI input shape mismatch: expected channels={self.ppi_input_channels}, "
            f"length={self.seq_len} but got {tuple(ppi.shape)}"
        )
        features = self.forward_features(ppi=ppi, flowstats=flowstats)
        class_preds = self.forward_head(features)
        return {
            "class_preds": class_preds,
            "features": features,
            "domain_preds": None,
        }
