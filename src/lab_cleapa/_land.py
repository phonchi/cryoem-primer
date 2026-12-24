"""教學用的二維構形密度：起點 A、終點 B、過渡態 C，能量有解析式。"""
import numpy as np

A, B, C = np.array([0., 0.]), np.array([3., 3.]), np.array([3., 0.])
W = np.array([.27, .27, .10, .08, .08, .20])                         # 混合比例
M = np.array([A, B, C, [1.5, 0], [3, 1.5], [1.5, 1.5]])               # 中心
S = np.array([[.35, .35], [.35, .35], [.30, .30], [.60, .22], [.22, .60], [1.3, 1.3]])


def density(x):
    d = (x[..., None, :] - M) / S
    return (W / (2 * np.pi * S.prod(1)) * np.exp(-.5 * (d ** 2).sum(-1))).sum(-1)


def energy(x):
    """F = -log p，以 kT 為單位，最低點定為 0。"""
    return -np.log(density(x)) + np.log(density(A))


def grad(x, h=1e-4):
    return np.stack([(energy(x + h * e) - energy(x - h * e)) / (2 * h) for e in np.eye(2)], -1)


def sample(n, rng):
    k = rng.choice(len(W), n, p=W)
    return M[k] + S[k] * rng.normal(size=(n, 2))


def redistribute(x):
    """把折線上的點重新排成等弧長。"""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]
    t = np.linspace(0, s[-1], len(x))
    return np.stack([np.interp(t, s, x[:, j]) for j in range(x.shape[1])], 1)


def string_method(x, grad, step=.004, iters=4000):
    """簡化弦法：每點沿負梯度走一步，再重新排成等弧長。"""
    for _ in range(iters):
        x = redistribute(x - step * grad(x))
    return x


def metrics(P, G, g):
    """CLEAPA 的三個距離：過渡態、平均、Hausdorff。G 含起點與終點。"""
    D = np.linalg.norm(G[:, None] - P[None], axis=2)
    return np.linalg.norm(P - g, axis=1).min(), D.min(1)[1:-1].mean(), max(D.min(1).max(), D.min(0).max())
