"""Shared helpers for repair variants — efficient (matmul) distances. Import these
instead of writing broadcast distance code (which allocates GBs and is ~100x slower)."""
import numpy as np


def sqdist(A, B):
    """[n,d],[m,d] -> [n,m] squared Euclidean via ||a-b||^2 = |a|^2 - 2ab + |b|^2."""
    return (A * A).sum(1)[:, None] - 2.0 * A @ B.T + (B * B).sum(1)[None, :]


def l2norm(X, eps=1e-8):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + eps)


def nearest_is_c(query, proto_c, stable_protos):
    """is-class-c per query iff the class-c prototype is closer than every stable prototype."""
    dc = sqdist(query, proto_c[None])[:, 0]
    ds = sqdist(query, stable_protos).min(1)
    return dc <= ds
