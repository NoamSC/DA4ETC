"""ArcFace (additive angular margin) head and loss for the multimodal backbone.

Reference: Deng et al., "ArcFace: Additive Angular Margin Loss for Deep Face
Recognition", CVPR 2019.

Design here keeps the change to the training loop minimal and keeps inference
untouched-compatible:

  * ArcMarginProduct replaces the plain nn.Linear classifier. Its forward returns
    the raw cosine similarity between L2-normalized features and L2-normalized
    class weights (shape [B, num_classes]). It takes NO labels, so
    model.forward() still works unchanged and argmax over these cosines is the
    ordinary prediction (the s scaling and the target-only margin are strictly
    monotone, so they never change argmax at inference).

  * ArcFaceLoss is the criterion. It receives those cosine logits plus the labels,
    adds the angular margin m to the TARGET class only, scales by s, and applies
    cross-entropy. All label-dependent logic lives here, not in the model.

So training = ArcMarginProduct head + ArcFaceLoss criterion; inference = the same
head read as cosine logits.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ArcMarginProduct(nn.Module):
    """Cosine-similarity classifier head: cos(theta) between normalized features
    and normalized per-class weight vectors. No margin, no scaling here (those are
    applied by ArcFaceLoss during training), so this is a drop-in for nn.Linear at
    inference time."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x):
        return F.linear(F.normalize(x, dim=1), F.normalize(self.weight, dim=1))

    def extra_repr(self):
        return f"in_features={self.in_features}, out_features={self.out_features}"


class ArcFaceLoss(nn.Module):
    """Additive angular margin cross-entropy.

    Given cosine logits (from ArcMarginProduct) and integer labels, replaces the
    target-class cosine cos(theta_y) with cos(theta_y + m), scales every logit by
    s, and applies cross-entropy. `easy_margin` and the Deng et al. threshold trick
    keep cos(theta + m) monotone when theta + m exceeds pi.
    """

    def __init__(self, s: float = 30.0, m: float = 0.5, easy_margin: bool = False,
                 weight=None):
        super().__init__()
        self.s = s
        self.m = m
        self.easy_margin = easy_margin
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)          # threshold: cos(pi - m)
        self.mm = math.sin(math.pi - m) * m      # cos(theta+m) linear extension
        self.register_buffer('ce_weight', weight if weight is not None else None)

    def forward(self, cosine, labels):
        # cosine: [B, C] in [-1, 1]; labels: [B]
        cosine = cosine.clamp(-1.0 + 1e-7, 1.0 - 1e-7)
        sine = torch.sqrt(1.0 - cosine.pow(2))
        phi = cosine * self.cos_m - sine * self.sin_m   # cos(theta + m)
        if self.easy_margin:
            phi = torch.where(cosine > 0, phi, cosine)
        else:
            # if theta + m > pi, fall back to the monotone linear extension
            phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1.0)
        output = one_hot * phi + (1.0 - one_hot) * cosine
        output = output * self.s
        return F.cross_entropy(output, labels, weight=self.ce_weight)
