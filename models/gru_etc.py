"""FS-Net-inspired BiGRU flow-sequence encoder for encrypted-traffic classification.

Second backbone family for the MEDIC model-agnosticism experiment. The multimodal
CESNET backbone (models/multimodal_cesnet.py) is a 1D-CNN over the PPI sequence plus
a flowstats MLP; this is a *recurrent* alternative so we can show the SAME MEDIC
detect+repair maintenance recovers drift on a different model family.

Faithful, no-payload realization of FS-Net (Liu et al., "FS-Net: A Flow Sequence
Network for Encrypted Traffic Classification," INFOCOM 2019): FS-Net is a
bidirectional-GRU flow-sequence encoder. Here the sequence is the existing
per-packet-information (PPI) metadata -- packet SIZE, DIRECTION, INTER-ARRIVAL
TIME -- NOT raw bytes / payload. A stacked BiGRU reads the [seq, channels]
sequence; the final forward+backward hidden states and the mean-pooled hidden
sequence are concatenated and projected to a shared embedding, which a linear
head classifies over the applications.

forward() returns a dict {'class_preds', 'features', 'domain_preds'} mirroring
Multimodal_CESNET so the existing frozen-inference / repair code reads
class_preds (logits) and features (the embedding) unchanged. flowstats is
accepted (same ((ppi, flowstats), y) batch contract as the CESNET loader) and is
optionally fused via a small MLP; by default PPI-only (fs-net style).
"""
from typing import Optional

import torch
import torch.nn as nn


class GRU_ETC(nn.Module):
    def __init__(self,
                 num_classes: int,
                 ppi_input_channels: int = 3,
                 seq_len: int = 30,
                 gru_hidden: int = 128,
                 gru_layers: int = 2,
                 gru_dropout: float = 0.2,
                 embed_dim: int = 256,
                 embed_dropout: float = 0.3,
                 use_flowstats: bool = False,
                 flowstats_input_size: int = 44,
                 flowstats_hidden: int = 128):
        super().__init__()
        self.num_classes = num_classes
        self.ppi_input_channels = ppi_input_channels
        self.seq_len = seq_len
        self.gru_hidden = gru_hidden
        self.gru_layers = gru_layers
        self.use_flowstats = use_flowstats
        self.embed_dim = embed_dim

        self.gru = nn.GRU(
            input_size=ppi_input_channels,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=gru_dropout if gru_layers > 1 else 0.0,
        )

        # Pooled representation = [last-forward-h, last-backward-h, mean-pool(fwd+bwd)]
        # -> 2*gru_hidden (last states, both directions) + 2*gru_hidden (mean pool).
        seq_feat_dim = 4 * gru_hidden

        if use_flowstats:
            self.flowstats_mlp = nn.Sequential(
                nn.Linear(flowstats_input_size, flowstats_hidden),
                nn.ReLU(inplace=False),
                nn.BatchNorm1d(flowstats_hidden),
                nn.Dropout(0.1),
            )
            fused_dim = seq_feat_dim + flowstats_hidden
        else:
            self.flowstats_mlp = None
            fused_dim = seq_feat_dim

        # Shared embedding (the ~256-d feature vector MEDIC / repair reads).
        self.embed = nn.Sequential(
            nn.Linear(fused_dim, embed_dim),
            nn.ReLU(inplace=False),
            nn.BatchNorm1d(embed_dim),
            nn.Dropout(embed_dropout),
        )

        self.classifier = nn.Linear(embed_dim, num_classes)

        # Kept for trainer compatibility (Multimodal_CESNET exposes these). No DANN
        # here -> domain head is always None.
        self.epoch = 0
        self.grl = None
        self.domain_classifier = None
        self.lambda_rgl = 0.0

    def set_epoch(self, epoch: int):
        """Trainer calls this each epoch (used by Multimodal_CESNET for the GRL
        schedule). No-op here besides recording it."""
        self.epoch = epoch

    def get_grad_norms(self) -> dict:
        """Feature-extractor vs class-predictor grad norms (trainer logs these)."""
        def norm(params):
            tot = 0.0
            for p in params:
                if p.grad is not None:
                    tot += p.grad.data.norm(2).item() ** 2
            return tot ** 0.5
        feat_params = list(self.gru.parameters()) + list(self.embed.parameters())
        if self.flowstats_mlp is not None:
            feat_params += list(self.flowstats_mlp.parameters())
        return {
            'feature_extractor': norm(feat_params),
            'class_predictor': norm(self.classifier.parameters()),
        }

    def forward_features(self, ppi, flowstats=None):
        # ppi: [N, C, T] (C=channels, T=seq_len) -> GRU wants [N, T, C].
        x = ppi.transpose(1, 2).contiguous()          # [N, T, C]
        out, h_n = self.gru(x)                         # out: [N, T, 2*H]; h_n: [L*2, N, H]
        # Last-layer forward / backward hidden states.
        h_fwd = h_n[-2]                                # [N, H]
        h_bwd = h_n[-1]                                # [N, H]
        mean_pool = out.mean(dim=1)                    # [N, 2*H]
        seq_feat = torch.cat([h_fwd, h_bwd, mean_pool], dim=1)  # [N, 4*H]
        if self.use_flowstats and self.flowstats_mlp is not None:
            fs = self.flowstats_mlp(flowstats)
            seq_feat = torch.cat([seq_feat, fs], dim=1)
        return self.embed(seq_feat)

    def forward(self, *x):
        if len(x) == 1:
            x = x[0]
        ppi, flowstats = x
        features = self.forward_features(ppi, flowstats)
        class_preds = self.classifier(features)
        return {
            'class_preds': class_preds,
            'features': features,
            'domain_preds': None,
        }
