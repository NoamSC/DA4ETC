"""Deep Fingerprinting (DF) 1D-CNN for encrypted-traffic classification.

Third, NAMED + CITED backbone family for the MEDIC model-agnosticism experiment.
The multimodal CESNET backbone (models/multimodal_cesnet.py) is a shallow 1D-CNN
over the PPI sequence plus a flowstats MLP; the BiGRU (models/gru_etc.py) is a
recurrent alternative. This is a *deep convolutional* alternative, an out-of-the-
box mainstream architecture, so we can show the SAME MEDIC detect+repair
maintenance recovers drift on a well-known cited model.

Faithful, no-payload realization of Deep Fingerprinting (Sirinam, Imani, Juarez,
Wright, "Deep Fingerprinting: Undermining Website Fingerprinting Defenses with
Deep Learning," ACM CCS 2018). DF is a deep 1D-CNN over the packet DIRECTION
sequence (its canonical input is the +-1 direction trace; NO raw bytes/payload).
Architecture (as published):

  4 convolutional blocks with increasing filters (32 -> 64 -> 128 -> 256):
    Conv1d(k=8) - BN - ELU - Conv1d(k=8) - BN - ELU - MaxPool(k=8, s=?) - Dropout
    (the FIRST block uses ELU per the paper; later blocks ReLU. We follow the
     reference DF implementation: block 1 activations = ELU, blocks 2-4 = ReLU,
     which is what the CCS'18 code released by the authors uses.)
  -> Flatten -> FC(512) - BN - ReLU - Dropout(0.7)
             -> FC(512) - BN - ReLU - Dropout(0.5)          <-- penultimate 512-d
                                                                 vector = EMBEDDING
  -> Linear(512 -> num_classes)  (softmax over the applications).

Here the "direction sequence" is the PPI DIRECTION channel (index 1 of the (3,30)
PPI tensor: [IPT, DIRECTIONS, SIZES]); optionally we also feed a signed-length
channel (direction * size). NO flowstats, NO raw packets.

forward() returns {'class_preds', 'features', 'domain_preds'} mirroring
Multimodal_CESNET / GRU_ETC so the frozen-inference and repair code read
class_preds (logits) and features (the 512-d embedding) unchanged. flowstats is
accepted (same ((ppi, flowstats), y) batch contract) and IGNORED (DF is
direction-only).

Reference: T. Sirinam, M. Imani, M. Juarez, M. Wright. "Deep Fingerprinting:
Undermining Website Fingerprinting Defenses with Deep Learning." Proc. ACM CCS
2018, pp. 1928-1943.
"""
from typing import Optional

import torch
import torch.nn as nn


class DF_ETC(nn.Module):
    def __init__(self,
                 num_classes: int,
                 ppi_input_channels: int = 3,
                 seq_len: int = 30,
                 use_signed_length: bool = False,
                 embed_dim: int = 512,
                 fc_dropout1: float = 0.7,
                 fc_dropout2: float = 0.5,
                 conv_dropout: float = 0.1,
                 kernel_size: int = 8,
                 pool_size: int = 8):
        super().__init__()
        self.num_classes = num_classes
        self.ppi_input_channels = ppi_input_channels
        self.seq_len = seq_len
        self.use_signed_length = use_signed_length
        self.embed_dim = embed_dim

        # DF input channels: direction (canonical). Optionally add a signed-length
        # channel (direction * size) -> 2 input channels. NO flowstats/raw bytes.
        in_ch = 2 if use_signed_length else 1
        self.in_ch = in_ch

        filters = [32, 64, 128, 256]
        # Per the released DF (CCS'18) code: block 1 uses ELU activations, blocks
        # 2-4 use ReLU. Kernel 8, pool 8, dropout after each block.
        acts = [nn.ELU, nn.ReLU, nn.ReLU, nn.ReLU]
        blocks = []
        prev = in_ch
        for bi, (f, act) in enumerate(zip(filters, acts)):
            pad = kernel_size // 2
            blocks.append(nn.Sequential(
                nn.Conv1d(prev, f, kernel_size=kernel_size, stride=1, padding=pad),
                nn.BatchNorm1d(f),
                act(inplace=False),
                nn.Conv1d(f, f, kernel_size=kernel_size, stride=1, padding=pad),
                nn.BatchNorm1d(f),
                act(inplace=False),
                nn.MaxPool1d(kernel_size=pool_size, stride=pool_size, padding=0,
                             ceil_mode=True),
                nn.Dropout(conv_dropout),
            ))
            prev = f
        self.conv = nn.Sequential(*blocks)

        # Infer the flattened conv-output size for this seq_len (short PPI seq of 30
        # -> the published DF was designed for length-5000 Tor traces; the conv/pool
        # stack still produces a valid, if small, feature map here).
        with torch.no_grad():
            dummy = torch.zeros(1, in_ch, seq_len)
            flat_dim = self.conv(dummy).flatten(1).shape[1]
        self.flat_dim = flat_dim

        # Two FC layers (512, 512) with BN + dropout; the second's output (before
        # the classifier) is the 512-d EMBEDDING that MEDIC / repair reads.
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, embed_dim),
            nn.BatchNorm1d(embed_dim),
            nn.ReLU(inplace=False),
            nn.Dropout(fc_dropout1),
            nn.Linear(embed_dim, embed_dim),
            nn.BatchNorm1d(embed_dim),
            nn.ReLU(inplace=False),
            nn.Dropout(fc_dropout2),
        )
        self.classifier = nn.Linear(embed_dim, num_classes)

        # Trainer-compat attributes (Multimodal_CESNET exposes these). No DANN.
        self.epoch = 0
        self.grl = None
        self.domain_classifier = None
        self.lambda_rgl = 0.0

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def get_grad_norms(self) -> dict:
        def norm(params):
            tot = 0.0
            for p in params:
                if p.grad is not None:
                    tot += p.grad.data.norm(2).item() ** 2
            return tot ** 0.5
        feat_params = list(self.conv.parameters()) + list(self.fc.parameters())
        return {
            'feature_extractor': norm(feat_params),
            'class_predictor': norm(self.classifier.parameters()),
        }

    def _select_input(self, ppi):
        # ppi: [N, C, T] with channel order [IPT, DIRECTIONS, SIZES]. DF uses the
        # DIRECTION channel (index 1); optionally a signed-length channel.
        direction = ppi[:, 1:2, :]                    # [N, 1, T]
        if self.use_signed_length:
            size = ppi[:, 2:3, :]                     # [N, 1, T]
            signed_len = direction * size             # [N, 1, T]
            return torch.cat([direction, signed_len], dim=1)  # [N, 2, T]
        return direction

    def forward_features(self, ppi, flowstats=None):
        x = self._select_input(ppi)
        x = self.conv(x)
        return self.fc(x)

    def forward(self, *x):
        if len(x) == 1:
            x = x[0]
        if isinstance(x, (list, tuple)):
            ppi = x[0]
            flowstats = x[1] if len(x) > 1 else None
        else:
            ppi, flowstats = x, None
        features = self.forward_features(ppi, flowstats)
        class_preds = self.classifier(features)
        return {
            'class_preds': class_preds,
            'features': features,
            'domain_preds': None,
        }
