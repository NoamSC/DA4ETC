# Adapted from the cesnet-models package (https://github.com/CESNET/cesnet-models),
# Copyright (c) 2023, CESNET. Licensed under the BSD 3-Clause License.
# This file contains the Multimodal_CESNET (mm-CESNET-v2) architecture as published
# upstream; modifications: added DANN gradient-reversal domain head and diagnostic
# utilities (set_epoch, get_grad_norms); forward() returns a dict with class
# predictions, features, and domain predictions.

from enum import Enum
from functools import partial
from typing import Optional, Union

import torch
import torch.nn.functional as F
from torch import nn

from models.dann_utils import GradientReversalLayer, compute_grl_lambda
from models.arcface import ArcMarginProduct
from models.rpl import RPLHead


class NormalizationEnum(Enum):
    BATCH_NORM = "batch-norm"
    GROUP_NORM = "group-norm"
    LAYER_NORM = "layer-norm"
    INSTANCE_NORM = "instance-norm"
    NO_NORM = "no-norm"
    def __str__(self): return self.value

def conv_norm_from_enum(size: int, norm_enum: NormalizationEnum, group_norm_groups: int = 16):
    if norm_enum == NormalizationEnum.BATCH_NORM:
        return nn.BatchNorm1d(size)
    elif norm_enum == NormalizationEnum.GROUP_NORM:
        return nn.GroupNorm(num_channels=size, num_groups=group_norm_groups)
    elif norm_enum == NormalizationEnum.INSTANCE_NORM:
        return nn.InstanceNorm1d(size)
    elif norm_enum == NormalizationEnum.NO_NORM:
        return nn.Identity()
    else:
        raise ValueError(f"Bad normalization for nn.Conv1d: {str(norm_enum)}")

def linear_norm_from_enum(size: int, norm_enum: NormalizationEnum):
    if norm_enum == NormalizationEnum.BATCH_NORM:
        return nn.BatchNorm1d(size)
    if norm_enum == NormalizationEnum.LAYER_NORM:
        return nn.LayerNorm(size)
    elif norm_enum == NormalizationEnum.NO_NORM:
        return nn.Identity()
    else:
        raise ValueError(f"Bad normalization for nn.Linear: {str(norm_enum)}")

class GeM(nn.Module):
    """
    https://www.kaggle.com/code/scaomath/g2net-1d-cnn-gem-pool-pytorch-train-inference
    """
    def __init__(self, kernel_size, p=3, eps=1e-6):
        super(GeM, self).__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.kernel_size = kernel_size
        self.eps = eps

    def forward(self, x):
        return self.gem(x, p=self.p, eps=self.eps) # type: ignore

    def gem(self, x, p: Union[int, nn.Parameter] = 3, eps=1e-6):
        return F.avg_pool1d(x.clamp(min=eps).pow(p), self.kernel_size).pow(1./p)

    def __repr__(self):
        return self.__class__.__name__ + \
                "(" + "kernel_size=" + str(self.kernel_size) + ", p=" + "{:.4f}".format(self.p.data.tolist()[0]) + \
                ", eps=" + str(self.eps) + ")"

class Multimodal_CESNET(nn.Module):
    def __init__(self, num_classes: int,
                       flowstats_input_size: int,
                       ppi_input_channels: int,
                       conv_normalization: NormalizationEnum = NormalizationEnum.BATCH_NORM, linear_normalization: NormalizationEnum = NormalizationEnum.BATCH_NORM,
                       cnn_ppi_channels1: int = 200, cnn_ppi_channels2: int = 300, cnn_ppi_channels3: int = 300, cnn_ppi_num_blocks: int = 3, cnn_ppi_depthwise: bool = False,
                       cnn_ppi_use_pooling: bool = True, cnn_ppi_dropout_rate: float = 0.1,
                       use_mlp_flowstats: bool = True, mlp_flowstats_size1: int = 225, mlp_flowstats_size2: int = 225, mlp_flowstats_num_hidden: int = 2, mlp_flowstats_dropout_rate: float = 0.1, add_ppi_to_mlp_flowstats: bool = False,
                       mlp_shared_size: int = 600, mlp_shared_num_hidden: int = 0, mlp_shared_dropout_rate: float = 0.2,
                       lambda_rgl: float = 0.0, lambda_grl_gamma: float = 10.0,
                       domain_classifier_hidden: int = 256, domain_classifier_dropout: float = 0.5,
                       arcface: bool = False,
                       rpl: bool = False, rpl_gamma: float = 1.0, rpl_use_dot: bool = True,
                       ):
        super().__init__()
        if add_ppi_to_mlp_flowstats and not use_mlp_flowstats:
            raise ValueError("add_ppi_to_mlp_flowstats requires use_mlp_flowstats")
        if cnn_ppi_depthwise and cnn_ppi_channels1 % ppi_input_channels != 0:
            raise ValueError(f"cnn_ppi_channels1 ({cnn_ppi_channels1}) must be divisible by ppi_input_channels ({ppi_input_channels}) when using cnn_ppi_depthwise")

        self.num_classes = num_classes
        self.flowstats_input_size = flowstats_input_size
        self.ppi_input_channels = ppi_input_channels
        self.use_mlp_flowstats = use_mlp_flowstats
        self.add_ppi_to_mlp_flowstats = add_ppi_to_mlp_flowstats
        self.mlp_shared_size = mlp_shared_size
        self.cnn_ppi_use_pooling = cnn_ppi_use_pooling

        CNN_PPI_OUTPUT_LEN = 10
        PPI_LEN = 30
        conv_norm = partial(conv_norm_from_enum, norm_enum=conv_normalization)
        linear_norm = partial(linear_norm_from_enum, norm_enum=linear_normalization)
        conv1d_groups = ppi_input_channels if cnn_ppi_depthwise else 1
        mlp_flowstats_input_size = flowstats_input_size + (ppi_input_channels * PPI_LEN) if add_ppi_to_mlp_flowstats else flowstats_input_size
        mlp_shared_input_size = mlp_flowstats_size2 if use_mlp_flowstats else 0
        if cnn_ppi_use_pooling:
            mlp_shared_input_size += cnn_ppi_channels3
        else:
            mlp_shared_input_size += cnn_ppi_channels3 * CNN_PPI_OUTPUT_LEN

        self.cnn_ppi = nn.Sequential(
            # [(W−K+2P)/S]+1
            # Input: 30 * 3
            nn.Conv1d(self.ppi_input_channels, cnn_ppi_channels1, kernel_size=7, stride=1, groups=conv1d_groups, padding=3),
            nn.ReLU(inplace=False),
            conv_norm(cnn_ppi_channels1),

            # 30 x channels1
            *(nn.Sequential(
                nn.Conv1d(cnn_ppi_channels1, cnn_ppi_channels1, kernel_size=5, stride=1, groups=conv1d_groups, padding=2),
                nn.ReLU(inplace=False),
                conv_norm(cnn_ppi_channels1),) for _ in range(cnn_ppi_num_blocks)),

            # 30 x channels1
            nn.Conv1d(cnn_ppi_channels1, cnn_ppi_channels2, kernel_size=5, stride=1),
            nn.ReLU(inplace=False),
            conv_norm(cnn_ppi_channels2),
            # 26 * channels2
            nn.Conv1d(cnn_ppi_channels2, cnn_ppi_channels2, kernel_size=5, stride=1),
            nn.ReLU(inplace=False),
            conv_norm(cnn_ppi_channels2),
            # 22 * channels2
            nn.Conv1d(cnn_ppi_channels2, cnn_ppi_channels3, kernel_size=4, stride=2),
            nn.ReLU(inplace=False),
            # 10 * channels3
            # CNN_PPI_OUTPUT_LEN = 10
        )
        if cnn_ppi_use_pooling:
            self.cnn_global_pooling = nn.Sequential(
                GeM(kernel_size=CNN_PPI_OUTPUT_LEN),
                nn.Flatten(),
                linear_norm(cnn_ppi_channels3),
                nn.Dropout(cnn_ppi_dropout_rate),
            )
        else:
            self.cnn_flatten_without_pooling = nn.Sequential(
                nn.Flatten(),
                linear_norm(cnn_ppi_channels3 * CNN_PPI_OUTPUT_LEN),
                nn.Dropout(cnn_ppi_dropout_rate),
            )
        self.mlp_flowstats = nn.Sequential(
            nn.Linear(mlp_flowstats_input_size, mlp_flowstats_size1),
            nn.ReLU(inplace=False),
            linear_norm(mlp_flowstats_size1),

            *(nn.Sequential(
                nn.Linear(mlp_flowstats_size1, mlp_flowstats_size1),
                nn.ReLU(inplace=False),
                linear_norm(mlp_flowstats_size1)) for _ in range(mlp_flowstats_num_hidden)),

            nn.Linear(mlp_flowstats_size1, mlp_flowstats_size2),
            nn.ReLU(inplace=False),
            linear_norm(mlp_flowstats_size2),
            nn.Dropout(mlp_flowstats_dropout_rate),
        )
        self.mlp_shared = nn.Sequential(
            nn.Linear(mlp_shared_input_size, mlp_shared_size),
            nn.ReLU(inplace=False),
            linear_norm(mlp_shared_size),
            nn.Dropout(mlp_shared_dropout_rate),

            *(nn.Sequential(
                nn.Linear(mlp_shared_size, mlp_shared_size),
                nn.ReLU(inplace=False),
                linear_norm(mlp_shared_size),
                nn.Dropout(mlp_shared_dropout_rate)) for _ in range(mlp_shared_num_hidden)),
        )
        # Classification head. With arcface, the plain linear head is replaced by a
        # cosine-similarity head (ArcMarginProduct); the additive angular margin is
        # applied in the ArcFaceLoss criterion, so forward() stays label-free and
        # inference reads class_preds as cosine logits (argmax is unchanged).
        # With rpl, the plain linear head is replaced by a reciprocal-point head
        # (RPLHead); forward() returns per-class logits = -(distance to reciprocal
        # point), so it stays label-free and inference reads class_preds as logits
        # (argmax = farthest reciprocal point, softmax = posterior). The open-space
        # margin R is applied in RPLLoss. arcface and rpl are mutually exclusive.
        if arcface and rpl:
            raise ValueError("arcface and rpl are mutually exclusive")
        self.arcface = arcface
        self.rpl = rpl
        if arcface:
            self.classifier = ArcMarginProduct(mlp_shared_size, num_classes)
        elif rpl:
            self.classifier = RPLHead(mlp_shared_size, num_classes,
                                      gamma=rpl_gamma, use_dot=rpl_use_dot)
        else:
            self.classifier = nn.Linear(mlp_shared_size, num_classes)

        # DANN components
        self.lambda_rgl = lambda_rgl
        self.lambda_grl_gamma = lambda_grl_gamma
        self.epoch = 0

        if lambda_rgl > 0:
            self.grl = GradientReversalLayer(lambda_=0.0)
            self.domain_classifier = nn.Sequential(
                nn.Linear(mlp_shared_size, domain_classifier_hidden),
                nn.ReLU(inplace=False),
                linear_norm(domain_classifier_hidden),
                nn.Dropout(domain_classifier_dropout),
                nn.Linear(domain_classifier_hidden, domain_classifier_hidden),
                nn.ReLU(inplace=False),
                linear_norm(domain_classifier_hidden),
                nn.Dropout(domain_classifier_dropout),
                nn.Linear(domain_classifier_hidden, 2),
            )
        else:
            self.grl = None
            self.domain_classifier = None

    def set_epoch(self, epoch: int):
        """Set current epoch. Used for scheduling GRL lambda."""
        self.epoch = epoch
        if self.lambda_rgl > 0 and self.grl is not None:
            self.grl.lambda_ = compute_grl_lambda(epoch, self.lambda_rgl, self.lambda_grl_gamma)
            print(f"Epoch {epoch}: GRL Lambda = {self.grl.lambda_}")

    def get_grad_norms(self) -> dict:
        """Compute gradient norms for different parts of the model."""
        def compute_norm(parameters):
            total_norm = 0.0
            for p in parameters:
                if p.grad is not None:
                    total_norm += p.grad.data.norm(2).item() ** 2
            return total_norm ** 0.5

        # Feature extractor includes CNN and MLP components
        feature_params = list(self.cnn_ppi.parameters()) + list(self.mlp_flowstats.parameters()) + list(self.mlp_shared.parameters())
        if self.cnn_ppi_use_pooling:
            feature_params += list(self.cnn_global_pooling.parameters())
        else:
            feature_params += list(self.cnn_flatten_without_pooling.parameters())

        result = {
            'feature_extractor': compute_norm(feature_params),
            'class_predictor': compute_norm(self.classifier.parameters()),
        }
        if self.domain_classifier is not None:
            result['domain_classifier'] = compute_norm(self.domain_classifier.parameters())
        return result

    def forward_features(self, ppi, flowstats):
        out = self.cnn_ppi(ppi)
        if self.cnn_ppi_use_pooling:
            out = self.cnn_global_pooling(out)
        else:
            out = self.cnn_flatten_without_pooling(out)
        if self.use_mlp_flowstats:
            if self.add_ppi_to_mlp_flowstats:
                flowstats_input = torch.column_stack([torch.flatten(ppi, 1), flowstats])
            else:
                flowstats_input = flowstats
            out_flowstats = self.mlp_flowstats(flowstats_input)
            out = torch.column_stack([out, out_flowstats])
        out = self.mlp_shared(out)
        return out

    def forward_head(self, x):
        return self.classifier(x)

    def forward(self, *x: tuple) -> dict:
        if len(x) == 1:
            x = x[0]
        ppi, flowstats = x

        # ppi has to be torch.Size([B, 3, 30]), flowstats has to be torch.Size([8, 44])
        assert ppi.shape[1] == self.ppi_input_channels and ppi.shape[2] == 30, f"PPI input shape mismatch: expected channels={self.ppi_input_channels}, length=30 but got {ppi.shape}"
        assert flowstats.shape[1] == self.flowstats_input_size, f"Flowstats input shape mismatch: expected size={self.flowstats_input_size} but got {flowstats.shape}"

        features = self.forward_features(ppi=ppi, flowstats=flowstats)
        class_preds = self.forward_head(features)

        # Domain prediction with gradient reversal
        if self.grl is not None and self.domain_classifier is not None:
            reversed_features = self.grl(features)
            domain_preds = self.domain_classifier(reversed_features)
        else:
            domain_preds = None

        return {
            'class_preds': class_preds,
            'features': features,
            'domain_preds': domain_preds,
        }
