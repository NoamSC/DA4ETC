"""Faithful FS-Net for encrypted-traffic classification (no raw packet bytes).

Reference
---------
C. Liu, L. He, G. Xiong, Z. Cao, and Z. Li,
"FS-Net: A Flow Sequence Network for Encrypted Traffic Classification,"
IEEE INFOCOM 2019 -- IEEE Conference on Computer Communications, pp. 1171-1179.
bibitem key: `fsnet2019`.

Why this file
-------------
Second backbone family for the MEDIC model-agnosticism experiment. The primary
CESNET backbone (models/multimodal_cesnet.py) is a 1D-CNN over the PPI sequence
plus a flowstats MLP. FS-Net is a *recurrent encoder-decoder* over the
packet-LENGTH sequence -- a different, published, cited architecture. Showing the
SAME MEDIC detect+repair maintenance recovers drift here too => MEDIC is
model-agnostic on a named ETC architecture, not a hand-rolled generic.

Faithful FS-Net design (Liu et al. 2019, Sec. III), realized without payload
--------------------------------------------------------------------------
FS-Net operates on the per-flow packet-length sequence with direction sign
(NO bytes / payload). The published network is:

  (1) LENGTH EMBEDDING. Each packet length is a token; a learned embedding maps
      it to a dense vector. Lengths (with direction sign) are z-scored floats in
      our PPI, so we bin them into a length vocabulary and embed the bin -- the
      published discrete-length-embedding, adapted to our normalized input.

  (2) STACKED BI-GRU ENCODER. A multi-layer bidirectional GRU reads the embedded
      length sequence. The flow representation is the concatenation of the final
      forward+backward hidden states across the stacked layers (FS-Net's
      "concatenate all layers' final states"), giving the encoder code z_e.

  (3) BI-GRU DECODER (reconstruction / autoencoder auxiliary). A bi-GRU decoder
      is driven by z_e and reconstructs the length-token sequence. The
      reconstruction cross-entropy over the length vocabulary is FS-Net's
      auxiliary autoencoder loss; z_d is its concatenated final states.

  (4) COMPOUND "DENSE FEATURE". FS-Net combines the encoder and decoder codes by
      concatenating [z_e, z_d, z_e*z_d, |z_e - z_d|] (the element-wise product
      and absolute-difference "compound features" of the paper), then a dense
      layer -> the shared EMBEDDING -> softmax over the applications.

Loss = classification CE + alpha * reconstruction CE (compute_loss below).

forward() returns {'class_preds', 'features', 'domain_preds', 'recon_logits'}
mirroring Multimodal_CESNET so the existing frozen-inference / repair code reads
class_preds (logits) and features (the shared embedding) unchanged. 'recon_logits'
is only used by the training loss.

Input contract: the same ((ppi, flowstats), y) batch as the CESNET loader. ppi is
[N, 3, 30] with channels [IPT, DIRECTION, SIZE] (z-scored). FS-Net's length-with-
direction token = SIZE * sign(DIRECTION); IAT (IPT) is optionally appended as a
second continuous channel to the embedded token (use_iat). flowstats is accepted
and ignored by default (PPI-only, fs-net style).
"""
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.dann_utils import GradientReversalLayer, compute_grl_lambda


class FSNet_ETC(nn.Module):
    def __init__(self,
                 num_classes: int,
                 ppi_input_channels: int = 3,
                 seq_len: int = 30,
                 length_vocab: int = 256,
                 length_embed_dim: int = 128,
                 gru_hidden: int = 128,
                 gru_layers: int = 2,
                 gru_dropout: float = 0.2,
                 compound_hidden: int = 256,
                 embed_dim: int = 256,
                 embed_dropout: float = 0.3,
                 use_iat: bool = False,
                 recon_alpha: float = 1.0,
                 # accepted for trainer/dataloader compatibility; PPI-only by default
                 use_flowstats: bool = False,
                 flowstats_input_size: int = 44,
                 flowstats_hidden: int = 128,
                 # DANN (domain-adversarial) head on the shared embedding. Mirrors
                 # Multimodal_CESNET: a gradient-reversal layer + a 2-hidden-layer
                 # domain-classifier MLP over the 256-d `embed` feature. Disabled by
                 # default (lambda_rgl=0), so forward() returns domain_preds=None and
                 # existing vanilla training / frozen inference are byte-unchanged.
                 lambda_rgl: float = 0.0,
                 lambda_grl_gamma: float = 10.0,
                 domain_classifier_hidden: int = 256,
                 domain_classifier_dropout: float = 0.5):
        super().__init__()
        self.num_classes = num_classes
        self.ppi_input_channels = ppi_input_channels
        self.seq_len = seq_len
        self.length_vocab = length_vocab
        self.gru_hidden = gru_hidden
        self.gru_layers = gru_layers
        self.use_iat = use_iat
        self.use_flowstats = use_flowstats
        self.recon_alpha = recon_alpha
        self.embed_dim = embed_dim

        # (1) length (with direction sign) -> discrete token -> learned embedding.
        # Padded positions (no packet) get a dedicated token index (0); real
        # length bins occupy 1..length_vocab-1. See _tokenize_lengths.
        self.length_embedding = nn.Embedding(length_vocab, length_embed_dim,
                                             padding_idx=0)
        enc_in = length_embed_dim + (1 if use_iat else 0)

        # (2) stacked bi-GRU ENCODER.
        self.encoder = nn.GRU(
            input_size=enc_in,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=gru_dropout if gru_layers > 1 else 0.0,
        )
        # encoder code = concat of final fwd+bwd states across all stacked layers
        code_dim = gru_layers * 2 * gru_hidden

        # (3) bi-GRU DECODER (reconstruction). Driven by the encoder code
        # (broadcast over time) to reconstruct the length-token sequence.
        self.decoder = nn.GRU(
            input_size=code_dim,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=gru_dropout if gru_layers > 1 else 0.0,
        )
        # reconstruction head: per-timestep classifier over the length vocabulary
        self.recon_head = nn.Linear(2 * gru_hidden, length_vocab)

        # (4) compound "dense feature": [z_e, z_d, z_e*z_d, |z_e - z_d|] -> dense.
        compound_in = 4 * code_dim
        if use_flowstats:
            self.flowstats_mlp = nn.Sequential(
                nn.Linear(flowstats_input_size, flowstats_hidden),
                nn.ReLU(inplace=False),
                nn.BatchNorm1d(flowstats_hidden),
                nn.Dropout(0.1),
            )
            compound_in += flowstats_hidden
        else:
            self.flowstats_mlp = None

        self.compound = nn.Sequential(
            nn.Linear(compound_in, compound_hidden),
            nn.SELU(inplace=False),
            nn.BatchNorm1d(compound_hidden),
            nn.Dropout(embed_dropout),
        )
        # shared EMBEDDING (the ~256-d feature MEDIC / repair reads).
        self.embed = nn.Sequential(
            nn.Linear(compound_hidden, embed_dim),
            nn.SELU(inplace=False),
            nn.BatchNorm1d(embed_dim),
            nn.Dropout(embed_dropout),
        )
        self.classifier = nn.Linear(embed_dim, num_classes)

        # DANN components (mirror Multimodal_CESNET). GRL sits between the shared
        # embedding and a domain-classifier MLP; the reversal weight is scheduled by
        # set_epoch via compute_grl_lambda(lambda_rgl, lambda_grl_gamma). Built only
        # when lambda_rgl > 0 so vanilla FSNet is unchanged.
        self.epoch = 0
        self.lambda_rgl = lambda_rgl
        self.lambda_grl_gamma = lambda_grl_gamma
        if lambda_rgl > 0:
            self.grl = GradientReversalLayer(lambda_=0.0)
            self.domain_classifier = nn.Sequential(
                nn.Linear(embed_dim, domain_classifier_hidden),
                nn.ReLU(inplace=False),
                nn.BatchNorm1d(domain_classifier_hidden),
                nn.Dropout(domain_classifier_dropout),
                nn.Linear(domain_classifier_hidden, domain_classifier_hidden),
                nn.ReLU(inplace=False),
                nn.BatchNorm1d(domain_classifier_hidden),
                nn.Dropout(domain_classifier_dropout),
                nn.Linear(domain_classifier_hidden, 2),
            )
        else:
            self.grl = None
            self.domain_classifier = None

    # ── trainer hooks ────────────────────────────────────────────────────────
    def set_epoch(self, epoch: int):
        self.epoch = epoch
        if self.lambda_rgl > 0 and self.grl is not None:
            self.grl.lambda_ = compute_grl_lambda(epoch, self.lambda_rgl, self.lambda_grl_gamma)
            print(f"Epoch {epoch}: GRL Lambda = {self.grl.lambda_}")

    def get_grad_norms(self) -> dict:
        def norm(params):
            tot = 0.0
            for p in params:
                if p.grad is not None:
                    tot += p.grad.data.norm(2).item() ** 2
            return tot ** 0.5
        feat = (list(self.length_embedding.parameters())
                + list(self.encoder.parameters())
                + list(self.decoder.parameters())
                + list(self.compound.parameters())
                + list(self.embed.parameters()))
        if self.flowstats_mlp is not None:
            feat += list(self.flowstats_mlp.parameters())
        result = {
            'feature_extractor': norm(feat),
            'class_predictor': norm(self.classifier.parameters()),
        }
        if self.domain_classifier is not None:
            result['domain_classifier'] = norm(self.domain_classifier.parameters())
        return result

    # ── input tokenization ───────────────────────────────────────────────────
    def _tokenize_lengths(self, ppi):
        """ppi: [N, C, T] with channels [IPT, DIRECTION, SIZE] (z-scored).
        Build the FS-Net length-with-direction token per packet and quantize into
        [1, length_vocab-1] (token 0 = the Embedding padding_idx, reserved).

        NOTE on padding: the CESNET loader z-scores per (channel,position), so a
        padded slot is NOT exactly 0 -- it becomes a CONSTANT z-scored value at that
        position, identical across all flows. That constant maps to a fixed length
        bin, which the length embedding learns as an implicit "no-packet" token (the
        same way the multimodal CNN absorbs padding). We therefore quantize every
        position uniformly and do not special-case a pad mask. The reconstruction
        loss still ignores token 0; real packets never map to 0 because the bin
        floor is 1. Returns (tokens[N,T], pad_mask[N,T]); pad_mask is unused
        downstream but kept for signature stability.
        """
        direction = ppi[:, 1, :]       # [N, T] z-scored direction
        size = ppi[:, 2, :]            # [N, T] z-scored length
        signed = size * torch.tanh(direction)   # length modulated by direction sign
        # squash to (0,1) via a logistic, then bin into 1..length_vocab-1.
        u = torch.sigmoid(signed)
        nbins = self.length_vocab - 1
        tok = torch.clamp((u * nbins).long() + 1, 1, self.length_vocab - 1)
        pad_mask = torch.zeros_like(tok, dtype=torch.bool)
        return tok, pad_mask

    # ── forward ──────────────────────────────────────────────────────────────
    def _encode(self, ppi):
        tokens, pad_mask = self._tokenize_lengths(ppi)   # [N, T]
        emb = self.length_embedding(tokens)              # [N, T, E]
        if self.use_iat:
            iat = ppi[:, 0, :].unsqueeze(-1)             # [N, T, 1]
            emb = torch.cat([emb, iat], dim=-1)
        # (2) encoder
        enc_out, enc_h = self.encoder(emb)               # enc_h: [L*2, N, H]
        # concat all layers' final fwd+bwd states -> code z_e  [N, L*2*H]
        z_e = enc_h.permute(1, 0, 2).reshape(enc_h.size(1), -1)
        return z_e, tokens, pad_mask

    def _decode(self, z_e):
        T = self.seq_len
        # broadcast the code over time as the decoder input (autoencoder driver).
        dec_in = z_e.unsqueeze(1).expand(-1, T, -1)      # [N, T, code_dim]
        dec_out, dec_h = self.decoder(dec_in)            # dec_out: [N, T, 2H]
        recon_logits = self.recon_head(dec_out)          # [N, T, vocab]
        z_d = dec_h.permute(1, 0, 2).reshape(dec_h.size(1), -1)  # [N, L*2*H]
        return recon_logits, z_d

    def forward_features(self, ppi, flowstats=None):
        z_e, _, _ = self._encode(ppi)
        _, z_d = self._decode(z_e)
        # (4) compound dense feature
        compound = torch.cat([z_e, z_d, z_e * z_d, torch.abs(z_e - z_d)], dim=1)
        if self.use_flowstats and self.flowstats_mlp is not None:
            compound = torch.cat([compound, self.flowstats_mlp(flowstats)], dim=1)
        h = self.compound(compound)
        return self.embed(h)

    def forward(self, *x):
        if len(x) == 1:
            x = x[0]
        ppi, flowstats = x
        z_e, tokens, pad_mask = self._encode(ppi)
        recon_logits, z_d = self._decode(z_e)
        compound = torch.cat([z_e, z_d, z_e * z_d, torch.abs(z_e - z_d)], dim=1)
        if self.use_flowstats and self.flowstats_mlp is not None:
            compound = torch.cat([compound, self.flowstats_mlp(flowstats)], dim=1)
        features = self.embed(self.compound(compound))
        class_preds = self.classifier(features)
        # Domain prediction with gradient reversal (None when the head is disabled).
        if self.grl is not None and self.domain_classifier is not None:
            domain_preds = self.domain_classifier(self.grl(features))
        else:
            domain_preds = None
        return {
            'class_preds': class_preds,
            'features': features,
            'domain_preds': domain_preds,
            'recon_logits': recon_logits,   # [N, T, vocab] for reconstruction loss
            'recon_target': tokens,          # [N, T] length tokens (ground truth)
        }

    def compute_loss(self, out, y, ce_criterion):
        """FS-Net loss = classification CE + recon_alpha * reconstruction CE.
        Padded positions (token 0) are ignored in the reconstruction CE."""
        cls_loss = ce_criterion(out['class_preds'], y)
        rl = out['recon_logits']            # [N, T, V]
        tgt = out['recon_target']           # [N, T]
        recon_loss = F.cross_entropy(
            rl.reshape(-1, rl.size(-1)), tgt.reshape(-1), ignore_index=0)
        return cls_loss + self.recon_alpha * recon_loss, cls_loss, recon_loss
