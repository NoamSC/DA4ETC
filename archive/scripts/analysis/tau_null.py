"""Shared tau-null calibration for the model-agnostic backbone MEDIC-maintenance
scripts (attn / df / fsnet).

Bug this fixes
--------------
The narrow-detector threshold was calibrated as

    tau = finite.mean() + tau_z * finite.std()

where `finite` are the per-class BBSE-corrected entropy residuals r_corr computed
ON THE REFERENCE WEEK ITSELF. On the reference week r_corr is ~0 by construction
(the reference's entropy is fully explained by its own label-shift model), so the
cross-class spread collapses. For a high-accuracy backbone this drives
null = 0 +/- 0 -> tau = 0, and MEDIC-narrow then flags EVERY positive residual,
spending ~the wide label budget instead of narrow's small one. The reference-week
point residual is the WRONG null.

Fix
---
Estimate the null distribution of r_corr UNDER HEALTH by BOOTSTRAP resampling the
reference-week rows B times: resample flows with replacement, recompute the
per-class r_corr each bootstrap with the SAME r_corr machinery, pool the per-class
residuals across bootstraps, and set

    tau = pooled_null.mean() + tau_z * pooled_null.std()

This is the label-free "mean + z*sigma" rule done correctly as a sampling
distribution rather than a single-week point estimate, yielding a small but
NON-ZERO tau even for a strong backbone.

Usage
-----
Each backbone script differs only in (a) N (=180 everywhere here) and (b) the
signature of its `r_corr_scores`. To stay faithful to "recompute the per-class
r_corr each time using the SAME r_corr_scores / build_reference machinery", callers
pass:

  - build_reference(true, pred, soft) -> ref   (reference tuple / object)
  - r_corr_fn(pred, soft, ref) -> np.ndarray[N]  (per-class residual; NaN where
    not scored)

We resample (true, pred, soft) rows with replacement, rebuild the reference on the
resampled rows, score r_corr on those same resampled rows, and pool the finite
per-class residuals. Rebuilding the reference per bootstrap is what makes the null
a proper HEALTH null: it captures the sampling variability of the whole detect
pipeline (confusion matrix + BBSE + per-cell entropy + region entropy) on a healthy
week, not just of the entropy means against a fixed reference.
"""
import numpy as np


def bootstrap_tau_null(true, pred, soft, build_reference, r_corr_fn,
                       tau_z=2.0, B=200, seed=0, verbose=True):
    """Bootstrap the reference week for a proper sampling null of r_corr.

    Parameters
    ----------
    true, pred, soft : np.ndarray
        Reference-week full-eval true labels, argmax predictions, softmax.
    build_reference : callable(true, pred, soft) -> ref
        The script's own reference builder (confusion / BBSE pinv / entropies).
    r_corr_fn : callable(pred, soft, ref) -> np.ndarray[N]
        The script's own per-class BBSE-corrected entropy residual (NaN where a
        class isn't scored). Some scripts take (pred, soft, *ref) instead of
        (pred, soft, ref); wrap accordingly at the call site.
    tau_z : float
        z multiplier for the mean+z*sigma rule.
    B : int
        Number of bootstrap resamples of the reference week.
    seed : int
        RNG seed for reproducibility.

    Returns
    -------
    tau : float
        pooled_null.mean() + tau_z * pooled_null.std().
    stats : dict
        {'null_mean', 'null_std', 'tau', 'B', 'tau_z', 'n_pooled'}.
    """
    rng = np.random.default_rng(seed)
    n = len(true)
    pooled = []
    for _ in range(B):
        idx = rng.integers(0, n, size=n)   # resample rows with replacement
        bt, bp, bs = true[idx], pred[idx], soft[idx]
        ref_b = build_reference(bt, bp, bs)
        r_b = r_corr_fn(bp, bs, ref_b)
        pooled.append(r_b[np.isfinite(r_b)])
    pooled = np.concatenate(pooled) if pooled else np.array([0.0])
    null_mean = float(pooled.mean())
    null_std = float(pooled.std())
    tau = float(null_mean + tau_z * null_std)
    if verbose:
        print(f"[bootstrap tau] B={B} tau_z={tau_z} pooled={len(pooled)} "
              f"null_mean={null_mean:.4f} null_std={null_std:.4f} tau={tau:.4f}")
    return tau, dict(null_mean=null_mean, null_std=null_std, tau=tau,
                     B=B, tau_z=tau_z, n_pooled=int(len(pooled)))


def refweek_tau_null(true, pred, soft, build_reference, r_corr_fn, tau_z=2.0,
                     verbose=True):
    """The ORIGINAL (degenerate) single-week point-estimate null, kept for
    reproducibility. tau = ref_r_corr.mean() + tau_z * ref_r_corr.std()."""
    ref = build_reference(true, pred, soft)
    r_ref = r_corr_fn(pred, soft, ref)
    finite = r_ref[np.isfinite(r_ref)]
    null_mean = float(finite.mean())
    null_std = float(finite.std())
    tau = float(null_mean + tau_z * null_std)
    if verbose:
        print(f"[refweek tau] tau_z={tau_z} null_mean={null_mean:.4f} "
              f"null_std={null_std:.4f} tau={tau:.4f}")
    return tau, dict(null_mean=null_mean, null_std=null_std, tau=tau,
                     tau_z=tau_z, n_pooled=int(len(finite)))
