"""本頁共用：會轉動的三維小分子、高斯基底，以及由投影做的平均、共變異數、PPCA 與 spectral volumes。"""
import numpy as np
from scipy.sparse.linalg import LinearOperator, cg

BODY = np.array([[-1.5, -1.0, 0.5], [-2.5, 2.0, -1.5], [-1.0, -2.5, -1.5], [-3.5, -0.5, 1.5]])
ARM = np.array([2.2, 4.0, 5.6])                                        # 臂上三顆高斯到軸的距離

def centers(theta):
    """固定的主體加一支繞 z 軸轉 θ（弧度）的臂；回傳每個構形的高斯中心 (n, 7, 3)。"""
    c = np.repeat(np.r_[BODY, np.zeros((3, 3))][None], len(theta), 0)
    c[:, 4:, 0] = np.outer(np.cos(theta), ARM) - .5; c[:, 4:, 1] = np.outer(np.sin(theta), ARM) - .5; c[:, 4:, 2] = .6
    return c

def gauss_volume(c, L=16, w=1.5):
    """寬度 w 的高斯放在 c (…, K, 3)，回傳體素值 (…, K, L³)。"""
    x = np.arange(L) - L // 2; e = np.exp(-(x - c[..., None]) ** 2 / (2 * w * w))
    return np.einsum("...i,...j,...k->...ijk", e[..., 2, :], e[..., 1, :], e[..., 0, :]).reshape(c.shape[:-1] + (-1,))

def gauss_project(c, R, L=16, w=1.5):
    """同一組高斯在方向 R (n,3,3) 的投影；c 為 (K,3) 或 (n,K,3)，回傳 (n, K, L²)。"""
    p = np.einsum("nij,nkj->nki", R, np.broadcast_to(c, (len(R),) + c.shape[-2:])); x = np.arange(L) - L // 2
    ex, ey = (np.exp(-(x - p[..., k, None]) ** 2 / (2 * w * w)) for k in (0, 1)); return np.sqrt(2 * np.pi) * w * np.einsum("nki,nkj->nkij", ey, ex).reshape(p.shape[:2] + (-1,))

def basis(step, rad=7.0):
    """半徑 rad 的球內、間距 step 的高斯基底中心。step 大就是低解析度。"""
    g = np.arange(-rad, rad + 1e-9, step); g = g - g.mean(); c = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    return c[np.linalg.norm(c, axis=1) <= rad]

def by_angle(a, na, *arrs):
    """每個方向把 arrs 加總（用來累積正規方程式）。"""
    out = [np.zeros((na,) + v.shape[1:]) for v in arrs]
    for o, v in zip(out, arrs): np.add.at(o, a, v)
    return out

def solve_expansion(y, a, P, F, lam):
    """min Σ_s ‖y_s − P_{a_s} Σ_l F_{sl} α_l‖² + λ Σ_l‖α_l‖²：F 全為 1 時是平均密度圖，F 為 Laplacian 特徵向量時是 spectral volumes。"""
    na, L, d = P.shape; r = F.shape[1]
    G, b = by_angle(a, na, F[:, :, None] * F[:, None, :], F[:, :, None] * y[:, None, :])
    M = np.einsum("aij,aik->ajk", P, P, optimize=True); rhs = np.einsum("ali,aij->lj", b, P, optimize=True)
    Mf = M.reshape(na, d * d)
    if r * d <= 2500:
        K = np.einsum("alm,ax->lmx", G, Mf, optimize=True).reshape(r, r, d, d).transpose(0, 2, 1, 3).reshape(r * d, r * d)
        return np.linalg.solve(K + lam * np.eye(r * d), rhs.ravel()).reshape(r, d)
    op = LinearOperator((r * d,) * 2, matvec=lambda v: (np.einsum("alm,amj->lj", G, np.einsum("ajk,mk->amj", M, v.reshape(r, d), optimize=True), optimize=True) + lam * v.reshape(r, d)).ravel())
    return cg(op, rhs.ravel(), rtol=1e-4, maxiter=150)[0].reshape(r, d)

def coords(R, a, P, W, s2):
    """潛在變數的後驗平均與共變異數（每個方向一個）；先驗 N(0,I)。"""
    PW = P @ W; S = np.linalg.inv(np.einsum("aij,aik->ajk", PW, PW) / s2 + np.eye(W.shape[1]))
    return np.einsum("njk,nk->nj", S[a], np.einsum("nij,ni->nj", PW[a], R)) / s2, S

def cov_pca(R, a, P, q, s2, iters=60):
    """最小平方共變異數 min Σ‖R_sR_sᵀ − P C Pᵀ − σ²I‖²（只能在低解析度做），取前 q 個主成分，回傳 W = U√λ。"""
    na, L, d = P.shape; cnt = np.bincount(a, minlength=na); M = np.einsum("aij,aik->ajk", P, P)
    RR, = by_angle(a, na, R[:, :, None] * R[:, None, :]); B = sum(P[i].T @ (RR[i] - cnt[i] * s2 * np.eye(L)) @ P[i] for i in range(na))
    A = lambda C: np.einsum("a,aij->ij", cnt, M @ C @ M)
    C = np.zeros((d, d)); r = B - A(C); p = r.copy(); rs = np.sum(r * r)
    for _ in range(iters):                                                      # 共軛梯度
        Ap = A(p); al = rs / np.sum(p * Ap); C += al * p; r -= al * Ap; new = np.sum(r * r); p = r + new / rs * p; rs = new
    l, U = np.linalg.eigh((C + C.T) / 2); return U[:, -q:] * np.sqrt(np.maximum(l[-q:], 1e-9))

def ppca(R, a, P, q, s2, rng, lam, iters=25):
    """投影資料的 PPCA：E 步每個方向一個 q×q 矩陣，M 步就是 solve_expansion 加上後驗共變異數。不建 d×d 矩陣。"""
    na, L, d = P.shape; W = rng.normal(size=(d, q)) * .1; cnt = np.bincount(a, minlength=na); M = np.einsum("aij,aik->ajk", P, P).reshape(na, d * d)
    for _ in range(iters):
        z, S = coords(R, a, P, W, s2)
        G, b = by_angle(a, na, z[:, :, None] * z[:, None, :], z[:, :, None] * R[:, None, :]); G = G + cnt[:, None, None] * S
        K = np.einsum("alm,ax->lmx", G, M, optimize=True).reshape(q, q, d, d).transpose(0, 2, 1, 3).reshape(q * d, q * d)
        W = np.linalg.solve(K + lam * np.eye(q * d), np.einsum("ali,aij->lj", b, P).ravel()).reshape(q, d).T
    return W

def knn_laplacian(z, r, k=20, density=0):
    """對稱 kNN 圖（二元權重）→ 可選的密度校正 W/(ρ_i ρ_j)^α → 對稱正規化 Laplacian 最小的 r 個特徵向量（欄長度 √n）。"""
    n = len(z); D = np.sum(z ** 2, 1); D = D[:, None] + D[None] - 2 * z @ z.T; np.fill_diagonal(D, np.inf)
    idx = np.argpartition(D, k, 1)[:, :k]; W = np.zeros((n, n)); W[np.arange(n)[:, None], idx] = 1; W = np.maximum(W, W.T)
    if density:
        rho = 1 / np.sqrt(np.take_along_axis(D, idx, 1).max(1) + 1e-12); W = W / np.outer(rho, rho) ** density
    d = W.sum(1); N = W / np.sqrt(np.outer(d, d))
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import eigsh
    l, v = eigsh(csr_matrix(N), r, which="LA", tol=1e-5, v0=np.ones(n)); o = np.argsort(-l)
    return v[:, o] * np.sqrt(n), 1 - l[o]
