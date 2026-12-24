"""教學版 γ-SUP：論文 Table 1 的直接寫法。"""
import numpy as np


def weight(d2, s):
    """q 指數權重 exp_{1-s}(-d2)；d2 是除以 τ² 之後的平方距離，超過 1/s 就是 0。"""
    return np.exp(np.log1p(-np.minimum(s * d2, 1 - 1e-6)) / s) * (s * d2 < 1)


def sqdist(A, B):
    return np.maximum((A * A).sum(-1)[..., :, None] + (B * B).sum(-1)[..., None, :] - 2 * A @ np.swapaxes(B, -1, -2), 0)


def gamma_sup(X, tau, s=0.025, blur=True, iters=300, tol=1e-3, trace=None):
    """blur=True 是 γ-SUP（資料跟著動）；False 是資料固定的 γ 估計。X: (n,d) 或 (重複,n,d)。"""
    data = X / tau                                    # 一開始每個點自成一群
    mu = data.copy()
    for t in range(iters):
        W = weight(sqdist(mu, mu if blur else data), s)
        new = W @ (mu if blur else data) / W.sum(-1, keepdims=True)
        move = np.abs(new - mu).max()
        mu = new
        if trace is not None:
            trace.append(mu * tau)
        if move < tol:
            break
    return mu * tau


def groups(mu, eps):
    """收斂後落在同一位置的點算同一群。"""
    lab = np.full(len(mu), -1); k = 0
    for i in range(len(mu)):
        if lab[i] < 0:
            lab[(lab < 0) & (((mu - mu[i]) ** 2).sum(1) < eps ** 2)] = k; k += 1
    return lab
