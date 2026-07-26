"""Reciprocal Point Learning (RPL / ARPL) head and loss for the multimodal backbone.

Reference:
  * Chen et al., "Learning Open Set Network with Discriminative Reciprocal Points",
    ECCV 2020.
  * Chen et al., "Adversarial Reciprocal Points Learning for Open Set Recognition",
    IEEE TPAMI 2021.

Why RPL here (and not objectosphere / entropic-open-set): we have NO unknown
samples at training time (closed-world 180 applications). RPL reserves open space
using ONLY known-class data. It learns, per class c, a RECIPROCAL POINT P_c (the
"otherness" prototype: what class c is NOT). A sample x is classified as c when it
sits FAR from P_c. An open-space regularization term then BOUNDS the distance of
each known sample to its own reciprocal point by a learnable margin R, which
squeezes the known classes toward their reciprocal points and leaves a bounded
OPEN REGION beyond R that no known class is trained to occupy. Drifted / novel
flows can fall into that reserved region and become detectable.

Design mirrors models/arcface.py so the change to the training loop is minimal and
inference is untouched-compatible:

  * RPLHead replaces the plain nn.Linear classifier. Its forward returns per-class
    LOGITS = -(distance to the reciprocal point), shape [B, num_classes]. It takes
    NO labels, so model.forward() still works unchanged, and argmax over these
    logits is the ordinary prediction (predict the class whose reciprocal-point
    distance is LARGEST, i.e. the least-negative logit). softmax over the logits is
    the class posterior.

  * RPLLoss is the criterion. It receives those logits plus the labels, applies
    cross-entropy (dot-plus-distance discriminability), and ADDS the open-space
    regularization that bounds each sample's distance to its own reciprocal point
    by the learnable margin R (read off the head). All the open-space / margin
    logic lives here, not in the model.

So training = RPLHead + RPLLoss criterion; inference = the same head read as
logits (negative reciprocal-point distances). The ADVERSARIAL variant (ARPL) is
enabled with the `adversarial` flag on the loss: it adds a symmetric term that
also pushes each sample AWAY from the OTHER classes' reciprocal points, tightening
the reserved open region (the TPAMI 2021 confusion / adversarial margin).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class RPLHead(nn.Module):
    """Reciprocal-point classifier head.

    Holds one reciprocal point P_c per class and a single learnable open-space
    margin R (a positive scalar). forward(x) returns per-class logits equal to the
    NEGATIVE squared-Euclidean distance between the feature x and each reciprocal
    point, optionally combined with the dot-product term as in the RPL paper:

        logit_c(x) = - dist(x, P_c)
        dist(x, P_c) = gamma * ( ||x - P_c||^2  -  <x, P_c> )      (default)

    The membership rule is "far from the reciprocal point", so argmax over the
    logits (least-negative distance) is the ordinary prediction. No labels are used
    here, so this is a drop-in for nn.Linear at inference time; the open-space
    margin R only participates in the loss.
    """

    def __init__(self, in_features: int, out_features: int, gamma: float = 1.0,
                 use_dot: bool = True, init_R: float = 1.0):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.gamma = gamma
        self.use_dot = use_dot
        # Reciprocal points: one learnable vector per class (the "otherness" proxy).
        self.points = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.normal_(self.points, std=0.1)
        # Learnable open-space margin R (kept positive via softplus of this raw
        # parameter). Bounds how far a known sample may sit from its reciprocal
        # point; everything beyond R is the reserved open region.
        self._raw_R = nn.Parameter(torch.tensor(float(init_R)))

    @property
    def R(self):
        # Positive margin. softplus keeps R > 0 without a hard clamp discontinuity.
        return F.softplus(self._raw_R)

    def distances(self, x):
        """Per-class distance d(x, P_c), shape [B, C]. Squared-Euclidean plus the
        optional dot term (RPL Eq. combining spatial and angular separation).

        The squared-Euclidean and dot terms are averaged over the feature dimension
        (divide by in_features), so distances stay O(1) regardless of the 600-d
        penultimate width. Without this normalization ||x-P||^2 is ~1e3, the
        open-space (d - R)^2 term is ~1e6 and swamps the CE term, and the ARPL
        hinge relu(R - d_other) is dead because every d_other >> R. Normalizing
        puts d, R, and the CE logits on comparable scales (the standard RPL/ARPL
        practice of measuring distance in a bounded, dimension-invariant metric)."""
        # ||x - P||^2 = ||x||^2 - 2<x,P> + ||P||^2
        x2 = (x * x).sum(1, keepdim=True)                      # [B,1]
        p2 = (self.points * self.points).sum(1)                # [C]
        xp = x @ self.points.t()                               # [B,C]
        sq = x2 - 2.0 * xp + p2.unsqueeze(0)                   # [B,C] = ||x-P||^2
        if self.use_dot:
            # Subtract the dot product so a sample far from AND anti-aligned with a
            # reciprocal point is maximally "not that class" (RPL open-space term).
            d = sq - xp
        else:
            d = sq
        # dimension-normalised so distances (and R) are O(1), not O(in_features).
        return self.gamma * d / self.in_features

    def forward(self, x):
        # logits = -distance, so argmax(logits) predicts the class whose reciprocal
        # point is FARTHEST (the RPL membership rule), and softmax is well-defined.
        return -self.distances(x)

    def extra_repr(self):
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"gamma={self.gamma}, use_dot={self.use_dot}")


class RPLLoss(nn.Module):
    """Reciprocal Point Learning loss.

    Combines:
      1. Classification: cross-entropy over the RPL logits (= -distance to each
         reciprocal point). This makes a sample far from its own reciprocal point
         and near the others' -> the discriminative RPL term.
      2. Open-space regularization: bounds each known sample's distance to its OWN
         reciprocal point by the learnable margin R, penalising (d(x, P_y) - R)^2.
         This squeezes the known classes inside a radius R around their reciprocal
         points and reserves the region beyond R as open space for non-members.

    ARPL (adversarial variant, `adversarial=True`) additionally pushes each sample
    AWAY from the OTHER classes' reciprocal points by a symmetric confusion margin,
    tightening the reserved region (TPAMI 2021). The margin R and the reciprocal
    points live on the RPLHead passed in as `head`; this loss only reads them.
    """

    def __init__(self, head: RPLHead, lam: float = 0.1, adversarial: bool = False,
                 weight=None):
        super().__init__()
        self.head = head
        self.lam = lam                       # open-space regularization weight
        self.adversarial = adversarial
        self.register_buffer('ce_weight', weight if weight is not None else None)

    def forward(self, logits, labels):
        # logits: [B, C] = -distance to each reciprocal point; labels: [B]
        labels = labels.view(-1).long()
        ce = F.cross_entropy(logits, labels, weight=self.ce_weight)

        # distance to each reciprocal point = -logit (recovered from the head output,
        # so the combined source+target forward in the trainer is transparent here).
        dist = -logits                                            # [B, C], >=~0
        R = self.head.R
        d_target = dist.gather(1, labels.view(-1, 1)).squeeze(1)  # d(x, P_y)  [B]

        # Open-space term: bound the known sample's distance to its own reciprocal
        # point by R. (d - R)^2 pulls known mass to the shell of radius R and leaves
        # everything beyond R unclaimed (the reserved open region).
        open_space = ((d_target - R) ** 2).mean()

        loss = ce + self.lam * open_space

        if self.adversarial:
            # ARPL confusion margin: also push each sample AWAY from the OTHER
            # classes' reciprocal points (large d to non-target points is good), so
            # the non-target distances are ENCOURAGED to stay >= R. Penalise only
            # the ones that fall inside R (hinge), which tightens the open region
            # without fighting the CE term on the target class.
            B, C = dist.shape
            mask = torch.ones_like(dist, dtype=torch.bool)
            mask.scatter_(1, labels.view(-1, 1), False)          # False on target
            d_other = dist[mask].view(B, C - 1)                  # [B, C-1]
            adv = F.relu(R - d_other).pow(2).mean()
            loss = loss + self.lam * adv

        return loss
