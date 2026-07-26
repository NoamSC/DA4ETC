"""Multimodal_WF: the repo's multimodal backbone adapted to Tor website-fingerprinting.

Same two-branch design as models/multimodal_cesnet.Multimodal_CESNET (a PPI 1D-CNN
branch + a flowstats MLP branch + a shared head, with an optional DANN
gradient-reversal domain head), but the PPI branch consumes a LONG cell sequence
[B, C, L] (C=2: direction, inter-arrival-time; L up to 5000) instead of the fixed
30-packet PPI. We keep the same channel widths/norm/dropout idiom and reuse the
GeM pooling and DANN utilities from the CESNET model, so this is recognizably the
"same backbone" ported to WF, not a new architecture.

Rationale (see figs/wf_temporal/): on the TemporalDrift set the drift lives in the
fine direction/timing sequence, while aggregate flowstats barely move over 270
days -> the sequence branch does the work; the flowstats branch is kept for
faithfulness to the multimodal design and is expected to be near-silent.

forward() returns a dict {class_preds, features, domain_preds} matching the CESNET
model so inference / TTA / DANN code is shared.
"""
from typing import Optional

import torch
import torch.nn as nn

from models.multimodal_cesnet import NormalizationEnum, conv_norm_from_enum, linear_norm_from_enum
from models.dann_utils import GradientReversalLayer, compute_grl_lambda


class Multimodal_WF(nn.Module):
    def __init__(self,
                 num_classes: int,
                 flowstats_input_size: int = 8,
                 ppi_input_channels: int = 2,
                 seq_len: int = 5000,
                 cnn_channels1: int = 200, cnn_channels2: int = 300, cnn_channels3: int = 300,
                 cnn_num_blocks: int = 3, cnn_dropout_rate: float = 0.1,
                 use_mlp_flowstats: bool = True,
                 mlp_flowstats_size: int = 128, mlp_flowstats_num_hidden: int = 1,
                 mlp_flowstats_dropout_rate: float = 0.1,
                 mlp_shared_size: int = 225, mlp_shared_num_hidden: int = 0,
                 mlp_shared_dropout_rate: float = 0.2,
                 conv_normalization: NormalizationEnum = NormalizationEnum.BATCH_NORM,
                 linear_normalization: NormalizationEnum = NormalizationEnum.BATCH_NORM,
                 # DANN
                 lambda_rgl: float = 0.0, lambda_grl_gamma: float = 10.0,
                 domain_classifier_hidden: int = 128, domain_classifier_dropout: float = 0.5):
        super().__init__()
        self.num_classes = num_classes
        self.flowstats_input_size = flowstats_input_size
        self.ppi_input_channels = ppi_input_channels
        self.seq_len = seq_len
        self.use_mlp_flowstats = use_mlp_flowstats

        conv_norm = lambda s: conv_norm_from_enum(s, conv_normalization)
        linear_norm = lambda s: linear_norm_from_enum(s, linear_normalization)

        # ---- PPI branch: 1D CNN over a long [C, L] sequence, progressive /4 pools ----
        layers = [
            nn.Conv1d(ppi_input_channels, cnn_channels1, kernel_size=7, stride=1, padding=3),
            nn.ReLU(inplace=False), conv_norm(cnn_channels1),
            nn.MaxPool1d(kernel_size=4),
        ]
        for _ in range(cnn_num_blocks):
            layers += [
                nn.Conv1d(cnn_channels1, cnn_channels1, kernel_size=5, stride=1, padding=2),
                nn.ReLU(inplace=False), conv_norm(cnn_channels1),
                nn.MaxPool1d(kernel_size=4),
            ]
        layers += [
            nn.Conv1d(cnn_channels1, cnn_channels2, kernel_size=5, stride=1, padding=2),
            nn.ReLU(inplace=False), conv_norm(cnn_channels2),
            nn.Conv1d(cnn_channels2, cnn_channels3, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=False), conv_norm(cnn_channels3),
        ]
        self.cnn_ppi = nn.Sequential(*layers)
        # length-agnostic global pooling (handles variable/long L robustly)
        self.cnn_global_pooling = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            linear_norm(cnn_channels3),
            nn.Dropout(cnn_dropout_rate),
        )
        ppi_out = cnn_channels3

        # ---- flowstats branch ----
        if use_mlp_flowstats:
            fl = [nn.Linear(flowstats_input_size, mlp_flowstats_size),
                  nn.ReLU(inplace=False), linear_norm(mlp_flowstats_size)]
            for _ in range(mlp_flowstats_num_hidden):
                fl += [nn.Linear(mlp_flowstats_size, mlp_flowstats_size),
                       nn.ReLU(inplace=False), linear_norm(mlp_flowstats_size)]
            fl += [nn.Dropout(mlp_flowstats_dropout_rate)]
            self.mlp_flowstats = nn.Sequential(*fl)
            shared_in = ppi_out + mlp_flowstats_size
        else:
            self.mlp_flowstats = None
            shared_in = ppi_out

        # ---- shared head ----
        sh = [nn.Linear(shared_in, mlp_shared_size), nn.ReLU(inplace=False),
              linear_norm(mlp_shared_size), nn.Dropout(mlp_shared_dropout_rate)]
        for _ in range(mlp_shared_num_hidden):
            sh += [nn.Linear(mlp_shared_size, mlp_shared_size), nn.ReLU(inplace=False),
                   linear_norm(mlp_shared_size), nn.Dropout(mlp_shared_dropout_rate)]
        self.mlp_shared = nn.Sequential(*sh)
        self.classifier = nn.Linear(mlp_shared_size, num_classes)

        # ---- DANN ----
        self.lambda_rgl = lambda_rgl
        self.lambda_grl_gamma = lambda_grl_gamma
        self.epoch = 0
        if lambda_rgl > 0:
            self.grl = GradientReversalLayer(lambda_=0.0)
            self.domain_classifier = nn.Sequential(
                nn.Linear(mlp_shared_size, domain_classifier_hidden), nn.ReLU(inplace=False),
                linear_norm(domain_classifier_hidden), nn.Dropout(domain_classifier_dropout),
                nn.Linear(domain_classifier_hidden, domain_classifier_hidden), nn.ReLU(inplace=False),
                linear_norm(domain_classifier_hidden), nn.Dropout(domain_classifier_dropout),
                nn.Linear(domain_classifier_hidden, 2),
            )
        else:
            self.grl = None
            self.domain_classifier = None

    def set_epoch(self, epoch: int):
        self.epoch = epoch
        if self.lambda_rgl > 0 and self.grl is not None:
            self.grl.lambda_ = compute_grl_lambda(epoch, self.lambda_rgl, self.lambda_grl_gamma)
            print(f"Epoch {epoch}: GRL Lambda = {self.grl.lambda_}")

    def forward_features(self, ppi, flowstats):
        out = self.cnn_global_pooling(self.cnn_ppi(ppi))
        if self.mlp_flowstats is not None:
            out = torch.column_stack([out, self.mlp_flowstats(flowstats)])
        return self.mlp_shared(out)

    def forward_head(self, x):
        return self.classifier(x)

    def forward(self, *x) -> dict:
        if len(x) == 1:
            x = x[0]
        ppi, flowstats = x
        assert ppi.shape[1] == self.ppi_input_channels, \
            f"PPI channels mismatch: expected {self.ppi_input_channels}, got {ppi.shape}"
        features = self.forward_features(ppi, flowstats)
        class_preds = self.forward_head(features)
        if self.grl is not None and self.domain_classifier is not None:
            domain_preds = self.domain_classifier(self.grl(features))
        else:
            domain_preds = None
        return {'class_preds': class_preds, 'features': features, 'domain_preds': domain_preds}
