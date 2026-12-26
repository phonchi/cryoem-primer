"""共同線距離的工具：合成多構形投影、取中央截線、算兩兩距離、建 kNN 圖。"""
import logging
import numpy as np
import networkx as nx
logging.disable(logging.CRITICAL)
from aspire.noise import WhiteNoiseAdder
from aspire.source import Simulation
from aspire.utils import Rotation
from aspire.volume import Volume
from _spa import volume, CENTERS, WIDTHS, AMPS

L = 32
# 三個構形：主體相同，一個小區塊在三個位置
SITES = np.array([[8, 4, 3], [-1, 9, 5], [2, -3, 10.0]])


def conformations(C=2, move=1.0):
    """move=1 時區塊在 SITES 之間完整移動；小於 1 表示移動較少。"""
    out = []
    for c in range(C):
        site = SITES[0] + move * (SITES[c] - SITES[0])
        out.append(volume(L, np.vstack([CENTERS, site]), np.r_[WIDTHS, 2.4], np.r_[AMPS, 1.3]))
    return Volume(np.array(out, np.float32))


def particles(states, snr, vols, seed=0, rots=None):
    """用 ASPIRE 產生投影。回傳含雜訊影像、乾淨影像、旋轉矩陣。"""
    n = len(states)
    R = Rotation.generate_random_rotations(n, seed=seed, dtype=np.float32) if rots is None else Rotation(rots.astype(np.float32))
    kw = dict(n=n, vols=vols, states=np.asarray(states) + 1, angles=R.angles, offsets=0, amplitudes=1, seed=seed, dtype=np.float32)
    clean = Simulation(**kw).images[:].asnumpy()
    if snr is None:
        return clean, clean, R.matrices
    noisy = Simulation(noise_adder=WhiteNoiseAdder(var=clean.var() / snr, seed=seed + 1), **kw).images[:].asnumpy()
    return noisy, clean, R.matrices


def lines(imgs, A=60, kmax=7):
    """每張影像 A 條中央截線（0 到 180 度），頻率 1..kmax。回傳 (n, A, kmax) 複數陣列。"""
    x = np.arange(L) - L // 2; th = np.pi * np.arange(A) / A; k = np.arange(1, kmax + 1) / L
    ex = np.exp(-2j * np.pi * np.einsum("a,k,x->akx", np.cos(th), k, x)); ey = np.exp(-2j * np.pi * np.einsum("a,k,x->akx", np.sin(th), k, x))
    return np.einsum("nakx,akx->nak", np.einsum("nyx,aky->nakx", imgs, ey, optimize=True), ex, optimize=True) / L


def line_dist(P, Q=None):
    """兩兩共同線距離：在所有線對中取最小的平方差。反方向的線是共軛。"""
    Q = P if Q is None else Q
    n, A, K = P.shape; q = Q.reshape(-1, K); D = np.zeros((n, len(Q)), np.float32)
    qr = np.concatenate([q.real, q.imag], 1).astype(np.float32); qc = np.concatenate([q.real, -q.imag], 1).astype(np.float32); q2 = (qr ** 2).sum(1)
    for i in range(n):
        p = np.concatenate([P[i].real, P[i].imag], 1).astype(np.float32)
        c = np.maximum(p @ qr.T, p @ qc.T)
        D[i] = ((p ** 2).sum(1)[:, None] + q2 - 2 * c).reshape(A, len(Q), A).min((0, 2))
    return D


def knn_graph(D, k):
    """每個點連到距離最小的 k 個點；任一方選中就連。"""
    D = D + np.diag(np.full(len(D), np.inf)); G = nx.Graph(); G.add_nodes_from(range(len(D)))
    G.add_edges_from((i, int(j)) for i in range(len(D)) for j in np.argpartition(D[i], k)[:k])
    return G


def labels(G, seed=0, resolution=1):
    com = nx.community.louvain_communities(G, seed=seed, resolution=resolution); lab = np.zeros(len(G), int)
    for c, m in enumerate(com):
        lab[list(m)] = c
    return lab


def accuracy(z, lab):
    """最佳一對一配對之下的正確率（群數可以不同）。"""
    from scipy.optimize import linear_sum_assignment
    C = np.zeros((z.max() + 1, lab.max() + 1), int); np.add.at(C, (z, lab), 1)
    a, b = linear_sum_assignment(-C); return C[a, b].sum() / len(z)


def split2(G):
    """模組度矩陣的最大特徵值的特徵向量，依正負號切成兩群。"""
    A = nx.to_numpy_array(G); k = A.sum(1); B = A - np.outer(k, k) / k.sum()
    return (np.linalg.eigh(B)[1][:, -1] > 0).astype(int)


def purity(z, lab):
    """每群取多數決之後的正確率；群切得越細越容易偏高。"""
    return sum(np.bincount(z[lab == c]).max() for c in np.unique(lab)) / len(z)


def same_edge(z, G):
    """圖中兩端屬於同一構形的邊所占的比例。"""
    return float(np.mean([z[a] == z[b] for a, b in G.edges]))


def denoise(Y, p0=10, r=20, iters=8):
    """2SDR：先做 p0×p0 的 MPCA，再用 PCA 留 r 個成分，最後重建影像。"""
    m = Y.mean(0); X = Y - m; B = np.linalg.eigh(np.einsum("nij,nik->jk", X, X))[1][:, -p0:]
    for _ in range(iters):
        XB = X @ B; A = np.linalg.eigh(np.einsum("nij,nkj->ik", XB, XB))[1][:, -p0:]
        AX = A.T @ X; B = np.linalg.eigh(np.einsum("nij,nik->jk", AX, AX))[1][:, -p0:]
    U, s, Vt = np.linalg.svd((A.T @ X @ B).reshape(len(X), -1), full_matrices=False)
    return m + A @ ((U[:, :r] * s[:r]) @ Vt[:r]).reshape(-1, p0, p0) @ B.T
