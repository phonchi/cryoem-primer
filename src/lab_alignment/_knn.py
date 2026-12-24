"""只看近鄰的 γ-SUP。"""
import numpy as np
from sklearn.neighbors import NearestNeighbors
from _gsup import weight


def knn_sup(F, tau, s=0.025, k=None, rounds=20, tol=1e-3, log=None):
    """k=None 是動態版，第 j 輪看 10+5j 個近鄰；給整數就是固定近鄰數。近鄰含自己。"""
    mu = np.asarray(F, float) / tau
    for j in range(rounds):
        kk = min(k or 10 + 5 * j, len(mu)); d, idx = NearestNeighbors(n_neighbors=kk, algorithm="brute").fit(mu).kneighbors(mu)
        w = weight(d ** 2, s); new = np.einsum("nk,nkd->nd", w, mu[idx]) / w.sum(1, keepdims=True)
        move = np.abs(new - mu).max(); mu = new
        if log is not None:
            log.append(kk)
        if move < tol:
            break
    return mu


def merge(mu, eps=0.05):
    """落在同一位置（eps 之內）的點算同一群；用網格加近鄰串接，不必兩兩比較。"""
    from scipy.sparse.csgraph import connected_components
    u, inv = np.unique(np.round(mu / 1e-3).astype(np.int64), axis=0, return_inverse=True)
    G = NearestNeighbors(radius=eps / 1e-3).fit(u).radius_neighbors_graph(u); return connected_components(G, directed=False)[1][inv.ravel()]


def sample(n, K=50, d=15, seed=0):
    """不平衡的 50 群：10 個大群占八成、40 個小群占兩成（和論文相同的比例），15 維、雜訊標準差 1。"""
    rng = np.random.default_rng(seed); p = np.r_[np.full(10, .08), np.full(40, .005)]; z = rng.choice(K, n, p=p)
    M = rng.normal(size=(K, d)) * 2.0; return M[z] + rng.normal(size=(n, d)), z
