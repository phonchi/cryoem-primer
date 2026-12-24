"""教學版 2SDR：四個步驟各一個函數。"""
import numpy as np

def top(S, k):
    w, V = np.linalg.eigh(S); return w[::-1], V[:, ::-1][:, :k]

def mpca(X, p0, q0, iters=50, tol=1e-9, B=None):
    """交替更新。回傳 A, B 與兩側全部的特徵值（X 已中心化）。"""
    n, p, q = X.shape
    row = lambda Y: (lambda Z: Z @ Z.T / n)(Y.transpose(1, 0, 2).reshape(p, -1))
    col = lambda Y: (lambda Z: Z.T @ Z / n)(Y.reshape(-1, q))
    if B is None: B = top(col(X), q0)[1]
    for _ in range(iters):
        lam, A = top(row(X @ B), p0)
        xi, Bn = top(col(A.T @ X), q0)
        done = np.linalg.norm(Bn @ Bn.T - B @ B.T) < tol; B = Bn
        if done: break
    lam, A = top(row(X @ B), p0)
    return A, B, lam, xi

def mp_quantile(t, beta):
    """Marchenko–Pastur 分布（變異數 1、β = 特徵數/樣本數 ≤ 1）的 t 分位數。"""
    a, b = (1 - beta ** .5) ** 2, (1 + beta ** .5) ** 2
    u = np.linspace(0, np.pi, 4001); x = a + (b - a) * (1 - np.cos(u)) / 2
    f = np.sin(u) ** 2 / x; F = np.concatenate([[0], np.cumsum((f[1:] + f[:-1]) / 2)])
    return np.interp(t, F / F[-1], x)

def noise_var(X, t=0.25):
    """每一列當成 n×q 的資料，用尾端特徵值的 t 分位數對照 MP 分布，再取各列平均。"""
    n, p, q = X.shape; out = []
    for i in range(p):
        s = np.linalg.eigvalsh(X[:, i].T @ X[:, i] / n)                # 由小到大
        v = np.quantile(s, t) / mp_quantile(t, q / n)
        s = s[s <= v * (1 + (q / n) ** .5) ** 2]                       # 丟掉超出雜訊上緣的
        out.append(np.quantile(s, t) / mp_quantile(t, q / n))
    return np.mean(out)

def df_grid(lam, xi, pu, qu, n):
    """所有 (p0, q0) 的自由度，p0 ≤ pu、q0 ≤ qu。"""
    p, q = len(lam), len(xi)
    g = lambda l, k: np.sum((l[:k, None] + l[None, k:]) / (l[:k, None] - l[None, k:]))
    ga = np.array([g(lam, k) for k in range(1, pu + 1)]); gb = np.array([g(xi, k) for k in range(1, qu + 1)])
    P, Q = np.meshgrid(np.arange(1, pu + 1), np.arange(1, qu + 1), indexing="ij")
    return p * q + (n - 1) * P * Q + ga[:, None] + gb[None, :]

def sure_grid(X, A, B, lam, xi, s2):
    """只做一次大維度的 MPCA，就算出整張 SURE 表。"""
    n, p, q = X.shape; pu, qu = A.shape[1], B.shape[1]
    E = np.mean((A.T @ X @ B) ** 2, 0)                                 # 每個係數的平均能量
    rss = np.mean(np.sum(X ** 2, (1, 2))) - np.cumsum(np.cumsum(E, 0), 1)
    return rss + 2 * s2 / n * df_grid(lam, xi, pu, qu, n) - p * q * s2

def gic_curve(delta, n, rmax=None):
    """2SDR 論文採用的 GIC；delta 是 vec(U) 樣本共變異數的特徵值，由大到小。"""
    m = len(delta); rmax = rmax or m - 1; out = []
    for r in range(1, rmax + 1):
        a, b = delta[:r], delta[r:]; tail = b.mean()
        pen = r * (r - 1) / 2 + np.sum(b[None] * (a[:, None] - a[-1]) / (a[-1] * (a[:, None] - b[None]))) + r + np.mean(b ** 2) / tail ** 2
        out.append(np.sum(np.log(a)) + (m - r) * np.log(tail) + np.log(n) / n * pen)
    return np.array(out)

def second_stage(X, A, B, r=None):
    """步驟 3、4：小影像拉成向量做 PCA，r 沒給就用 GIC 選。"""
    n = len(X); U = (A.T @ X @ B).reshape(n, -1)
    d, G = top(U.T @ U / n, U.shape[1])
    if r is None: r = int(np.argmin(gic_curve(d, n)) + 1) if len(d) > 1 else 1
    G = G[:, :r]; score = U @ G
    rec = A @ (score @ G.T).reshape(n, A.shape[1], B.shape[1]) @ B.T
    return r, score, rec, d

def two_sdr(Y, pu, qu, s2=None):
    """完整流程。Y: (n,p,q) 含雜訊影像。"""
    mean = Y.mean(0); X = Y - mean
    A, B, lam, xi = mpca(X, pu, qu)                                    # 步驟 1：用夠大的維度
    s2 = noise_var(X) if s2 is None else s2                            # 步驟 2：σ² 與 SURE
    S = sure_grid(X, A, B, lam, xi, s2)
    p0, q0 = (int(v) + 1 for v in np.unravel_index(S.argmin(), S.shape))
    r, score, rec, d = second_stage(X, A[:, :p0], B[:, :q0])           # 步驟 3、4
    return dict(p0=p0, q0=q0, r=r, s2=s2, sure=S, score=score, rec=rec + mean, d=d, A=A, B=B, X=X, mean=mean)
