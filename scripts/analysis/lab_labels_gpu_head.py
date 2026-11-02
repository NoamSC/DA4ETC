"""GPU version of the shipped repair head, for the lab-labels study.

The shipped head is sklearn 1.3.2 LogisticRegression(C=1, class_weight='balanced',
solver='lbfgs', max_iter=200), multinomial, cold start. For lbfgs, sklearn minimizes

    sum_i sw_i * CE(softmax(W x_i + b), y_i) + 0.5 * (1/C) * ||W||_F^2     (b not penalized)

with sw_i = n / (n_classes * count(y_i)) ('balanced'), w0 = 0, over the parameter
vector ravel(order='F') of the (n_classes, n_features + 1) matrix [W | b], using
scipy.optimize.minimize(method='L-BFGS-B', jac=True,
                        options={'iprint': -1, 'gtol': 1e-4, 'maxiter': 200}).

This module keeps that exact optimizer call (same scipy routine, options, layout, start)
and moves only the float64 loss/gradient evaluation to the GPU with torch, so the
optimization path is sklearn's up to floating-point summation order. The result is
returned as a fitted sklearn LogisticRegression, so predict / predict_proba /
decision_function and every downstream helper (BBSE prior, eval_with_prior) are the
shipped code paths.
"""
import numpy as np
from scipy import optimize
from sklearn.linear_model import LogisticRegression

C_DEFAULT = 1.0
MAX_ITER = 200
TOL = 1e-4
# Above this many training rows, X is kept on the GPU in float32 and up-cast to float64 in
# row chunks for each loss/gradient (float32 -> float64 is exact, so only the summation
# grouping changes). At or below it the code path is the one validated against sklearn.
CHUNK_ROWS_THRESHOLD = 2_500_000
CHUNK = 1_000_000


def _balanced_sw(yi, n_classes):
    counts = np.bincount(yi, minlength=n_classes).astype(np.float64)
    return len(yi) / (n_classes * counts[yi])


def objective_numpy(coef_full, X, yi, sw, C=C_DEFAULT):
    """Reference objective (float64, CPU) at a (n_classes, n_features+1) [W | b]."""
    W, b = coef_full[:, :-1], coef_full[:, -1]
    raw = X @ W.T + b
    m = raw.max(axis=1, keepdims=True)
    lse = (m[:, 0] + np.log(np.exp(raw - m).sum(axis=1)))
    ce = lse - raw[np.arange(len(yi)), yi]
    return float(np.sum(sw * ce) + 0.5 / C * np.sum(W * W))


def fit_lr_gpu(X, y, C=C_DEFAULT, max_iter=MAX_ITER, tol=TOL, device=None, init=None):
    """Fit the shipped head on GPU. Returns a fitted sklearn LogisticRegression with
    extra attributes final_objective_ and n_fun_evals_."""
    import torch
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    chunked = len(y) > CHUNK_ROWS_THRESHOLD
    X = np.asarray(X, dtype=np.float32 if chunked else np.float64)
    classes = np.unique(y)
    yi = np.searchsorted(classes, y)
    K, d = len(classes), X.shape[1]
    sw = _balanced_sw(yi, K)

    tX = torch.from_numpy(X).to(device)
    ty = torch.from_numpy(yi.astype(np.int64)).to(device)
    tsw = torch.from_numpy(sw).to(device)
    ar = torch.arange(len(yi), device=device)
    inv_c = 1.0 / C

    def fun(w):
        Wf = np.reshape(w, (K, d + 1), order='F')
        tW = torch.from_numpy(np.ascontiguousarray(Wf)).to(device)
        coef, b = tW[:, :d], tW[:, d]
        if not chunked:
            raw = tX @ coef.T + b
            lse = torch.logsumexp(raw, dim=1)
            loss = torch.sum(tsw * (lse - raw[ar, ty])) + 0.5 * inv_c * torch.sum(coef * coef)
            G = torch.exp(raw - lse[:, None])
            G[ar, ty] -= 1.0
            G *= tsw[:, None]
            grad = torch.empty((K, d + 1), dtype=torch.float64, device=device)
            grad[:, :d] = G.T @ tX + inv_c * coef
            grad[:, d] = G.sum(dim=0)
            return float(loss.item()), grad.cpu().numpy().ravel(order='F')
        loss = 0.5 * inv_c * torch.sum(coef * coef)
        gW = inv_c * coef.clone()
        gb = torch.zeros(K, dtype=torch.float64, device=device)
        for a0 in range(0, len(yi), CHUNK):
            a1 = min(a0 + CHUNK, len(yi))
            xc = tX[a0:a1].double()
            raw = xc @ coef.T + b
            lse = torch.logsumexp(raw, dim=1)
            arc = torch.arange(a1 - a0, device=device)
            loss = loss + torch.sum(tsw[a0:a1] * (lse - raw[arc, ty[a0:a1]]))
            G = torch.exp(raw - lse[:, None])
            G[arc, ty[a0:a1]] -= 1.0
            G *= tsw[a0:a1, None]
            gW += G.T @ xc
            gb += G.sum(dim=0)
            del xc, raw, G
        grad = torch.empty((K, d + 1), dtype=torch.float64, device=device)
        grad[:, :d] = gW
        grad[:, d] = gb
        return float(loss.item()), grad.cpu().numpy().ravel(order='F')

    W0 = np.zeros((K, d + 1), order='F', dtype=np.float64)
    if init is not None:                       # warm start: (classes, coef, intercept) of a previous head
        pc, pcoef, pint = init
        pos = {int(c): i for i, c in enumerate(pc)}
        for j, c in enumerate(classes):
            if int(c) in pos:
                W0[j, :d] = pcoef[pos[int(c)]]
                W0[j, d] = pint[pos[int(c)]]
    w0 = W0.ravel(order='F')
    res = optimize.minimize(fun, w0, method='L-BFGS-B', jac=True,
                            options={'iprint': -1, 'gtol': tol, 'maxiter': max_iter})
    Wf = np.reshape(res.x, (K, d + 1), order='F')

    clf = LogisticRegression(max_iter=max_iter, C=C, class_weight='balanced',
                             solver='lbfgs', n_jobs=1)
    clf.classes_ = classes
    clf.coef_ = np.ascontiguousarray(Wf[:, :d])
    clf.intercept_ = np.ascontiguousarray(Wf[:, d])
    clf.n_features_in_ = d
    clf.n_iter_ = np.array([min(res.nit, max_iter)], dtype=np.int32)
    clf.final_objective_ = float(res.fun)
    clf.chunked_ = bool(chunked)
    clf.n_fun_evals_ = int(res.nfev)
    del tX
    if device != 'cpu':
        torch.cuda.empty_cache()
    return clf


def sklearn_objective(clf, X, y, C=C_DEFAULT):
    """Objective of any fitted head on (X, y), computed with objective_numpy."""
    classes = clf.classes_
    yi = np.searchsorted(classes, y)
    sw = _balanced_sw(yi, len(classes))
    full = np.hstack([clf.coef_, clf.intercept_[:, None]])
    return objective_numpy(full, np.asarray(X, np.float64), yi, sw, C)
