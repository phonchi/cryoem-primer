"""變點模型：影像序列分成幾段，段內平均相同；段落的後驗機率由前後遞迴得到。"""
import numpy as np
from scipy.special import logsumexp

def segment_posterior(Y, s2, mu0, tau2, p):
    """Y: (T, 像素)。先驗：每段的平均 ~ N(mu0, tau2)，每一個影格以機率 p 換段。
    回傳 logP[i,j]：第 i 到 j 個影格恰為一段的後驗對數機率，以及對數邊際概似。"""
    T, d = Y.shape; Z = Y - mu0; c1 = np.vstack([np.zeros(d), np.cumsum(Z, 0)]); c2 = np.concatenate([[0], np.cumsum(np.sum(Z ** 2, 1))])
    m = np.arange(T)[None] - np.arange(T)[:, None] + 1.0; ok = m > 0; mm = np.where(ok, m, 1)
    S2 = np.sum((c1[None, 1:] - c1[:-1, None]) ** 2, 2); ss = c2[None, 1:] - c2[:-1, None]
    seg = -.5 * (d * mm * np.log(2 * np.pi * s2) + d * np.log1p(mm * tau2 / s2) + ss / s2 - S2 * tau2 / (s2 * (s2 + mm * tau2)))
    seg = np.where(ok, seg + (mm - 1) * np.log1p(-p), -np.inf)         # 段內不換
    enter = np.where(np.arange(T) > 0, np.log(p), 0)
    F = np.zeros(T + 1); B = np.zeros(T + 1)                           # F[k]：前 k 個影格；B[k]：第 k 個影格以後
    for k in range(1, T + 1): F[k] = logsumexp(F[:k] + enter[:k] + seg[:k, k - 1])
    for k in range(T - 1, -1, -1): B[k] = logsumexp(seg[k, k:] + np.where(np.arange(k, T) < T - 1, np.log(p), 0) + B[k + 1:])
    return F[:T, None] + enter[:, None] + seg + np.where(np.arange(T) < T - 1, np.log(p), 0)[None] + B[None, 1:] - F[T], F[T]

def smooth(Y, s2, mu0, tau2, logP, draws=0, rng=None):
    """每一個影格的後驗平均；draws > 0 時另從混合分布抽樣，回傳 95% 區間。"""
    T, d = Y.shape; c = np.vstack([np.zeros(d), np.cumsum(Y, 0)]); mean = np.zeros_like(Y); lo, hi = np.zeros_like(Y), np.zeros_like(Y)
    I, J = np.where(np.exp(logP) > 1e-8); w = np.exp(logP[I, J]); m = J - I + 1.0
    v = 1 / (m / s2 + 1 / tau2); mu = v[:, None] * ((c[J + 1] - c[I]) / s2 + mu0 / tau2)
    for t in range(T):
        k = (I <= t) & (t <= J); a = w[k] / w[k].sum(); mean[t] = a @ mu[k]
        if draws: q = rng.choice(k.sum(), draws, p=a); x = mu[k][q] + np.sqrt(v[k][q])[:, None] * rng.normal(size=(draws, d)); lo[t], hi[t] = np.quantile(x, [.025, .975], 0)
    return (mean, lo, hi) if draws else mean
