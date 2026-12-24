"""本徵維度的基本估計量，都只用最近鄰。"""
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.neighbors import NearestNeighbors


def neighbors(X, k):
    """每點到前 k 個鄰居的距離與編號（不含自己）。"""
    d, i = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)
    return d[:, 1:], i[:, 1:]


def lpca(X, k=30, keep=.95):
    """局部 PCA：前幾個方向的變異達到 keep，取各點平均。"""
    _, i = neighbors(X, k)
    Y = X[i] - X[i].mean(1, keepdims=True)
    s = np.linalg.svd(Y, compute_uv=False) ** 2
    c = np.cumsum(s, 1) / s.sum(1, keepdims=True)
    return ((c < keep).sum(1) + 1).mean()


def mle(X, k=10):
    """Levina–Bickel，把各點的倒數平均後再取倒數。"""
    r, _ = neighbors(X, k)
    return 1 / (np.log(r[:, -1:] / r[:, :-1]).sum(1) / (k - 1)).mean()


def twonn(X):
    """r2/r1 服從 Pareto 分布的最大概似估計。"""
    r, _ = neighbors(X, 2)
    return len(X) / np.log(r[:, 1] / r[:, 0]).sum()


def mind_ml(X, k=10):
    """ρ = r_1 / r_(k+1) 的最大概似估計。"""
    r, _ = neighbors(X, k + 1)
    rho = r[:, 0] / r[:, -1]
    nll = lambda d: -(np.log(d) + (d - 1) * np.log(rho) + (k - 1) * np.log1p(-rho ** d)).mean()
    return minimize_scalar(nll, bounds=(.1, 500), method="bounded").x


def ball(n, d, rng):
    """d 維單位球內的均勻分布。"""
    x = rng.normal(size=(n, d)); x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x * rng.random((n, 1)) ** (1 / d)


def sphere(n, d, rng):
    """d 維球面，放在 d+1 維空間。"""
    x = rng.normal(size=(n, d + 1)); return x / np.linalg.norm(x, axis=1, keepdims=True)


def swiss(n, rng):
    """瑞士捲：二維面捲進三維。"""
    t = 1.5 * np.pi * (1 + 2 * rng.random(n))
    return np.c_[t * np.cos(t), 21 * rng.random(n), t * np.sin(t)]


def angles(X, k=10):
    """每點對 k 個鄰居的兩兩夾角。"""
    _, i = neighbors(X, k)
    v = X[i] - X[:, None]; v /= np.linalg.norm(v, axis=2, keepdims=True)
    a, b = np.triu_indices(k, 1)
    return np.arccos(np.clip((v[:, a] * v[:, b]).sum(-1), -1, 1))


ESTIMATORS = {"局部 PCA": lpca, "MLE": mle, "TWO-NN": twonn, "MiND": mind_ml}
