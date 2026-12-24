"""教學版 EM-PCA 與 EM-2SDR。同一個觀看方向的影像共用投影矩陣，統計量按方向彙整。"""
import numpy as np

def kron_basis(U1, U2, U3):
    """W = (U2⊗U3⊗U1) 的張量版：W[(i1,i2,i3),(k1,k2,k3)] = U1[i1,k1] U2[i2,k2] U3[i3,k3]。"""
    D, P = U1.shape; return np.einsum("ia,jb,kc->ijkabc", U1, U2, U3).reshape(D ** 3, P ** 3)

def e_step(I, view, AW, Sz, s2):
    """每張影像的事後平均與共變異數。AW: (V, 像素, K)。共變異數只和方向有關。"""
    H = np.einsum("vpk,vpl->vkl", AW, AW)
    C = np.linalg.inv(np.linalg.inv(Sz)[None] + H / s2)                # (V,K,K)
    Ez = np.empty((len(I), AW.shape[2]))
    for v in range(len(AW)): m = view == v; Ez[m] = I[m] @ AW[v] @ C[v] / s2
    return Ez, C

def stats(I, view, Ez, C):
    """M 步要用的和：R_v = Σ I E[z]ᵀ，N_v = Σ E[z zᵀ]。"""
    V = len(C); cnt = np.bincount(view, minlength=V); R = np.empty((V, I.shape[1], Ez.shape[1])); N = np.empty_like(C)
    for v in range(V): m = view == v; R[v] = I[m].T @ Ez[m]; N[v] = Ez[m].T @ Ez[m] + cnt[v] * C[v]
    return R, N

def new_s2(I, AW, R, N):
    fit = np.sum(I ** 2) - 2 * np.sum(R * AW) + np.einsum("vpk,vkl,vpl->", AW, N, AW, optimize=True)
    return fit / I.size

def update_factor(A, U, mode, R, N):
    """其他兩個因子固定時，期望平方誤差是 U_mode 的二次函數，直接解線性方程組。"""
    V, p = A.shape[:2]; D, P = U[0].shape; At = A.reshape(V, p, D, D, D); let = "ijk"; fac = "abc"; o = [m for m in range(3) if m != mode]
    T = np.einsum(f"vpijk,{let[o[0]]}{fac[o[0]]},{let[o[1]]}{fac[o[1]]}->vp{let[mode]}{fac[o[0]]}{fac[o[1]]}", At, U[o[0]], U[o[1]], optimize=True)
    Rm = np.moveaxis(R.reshape(V, p, P, P, P), 2 + mode, 2).reshape(V, p, P, P * P); T = T.reshape(V, p, D, P * P)
    perm = [mode, *o]; Nm = N.reshape((V,) + (P,) * 6).transpose(0, *(1 + m for m in perm), *(4 + m for m in perm)).reshape(V, P, P * P, P, P * P)
    b = np.einsum("vpim,vpam->ia", T, Rm, optimize=True)
    G = np.einsum("vpim,vpjn->vimjn", T, T, optimize=True); H = np.einsum("vimjn,vambn->iajb", G, Nm, optimize=True).reshape(D * P, D * P)
    U[mode] = np.linalg.solve(H + 1e-8 * np.trace(H) / len(H) * np.eye(len(H)), b.ravel()).reshape(D, P)

def em_2sdr(I, view, A, P, iters, rng, s2):
    D = round(A.shape[2] ** (1 / 3)); U = [np.linalg.qr(rng.normal(size=(D, P)))[0] for _ in range(3)]; path = []
    Sz = np.eye(P ** 3) * s2 * A.shape[0] * A.shape[1] / np.linalg.norm(A @ kron_basis(*U)) ** 2   # 起點的尺度與資料相同
    for _ in range(iters):
        W = kron_basis(*U); AW = A @ W; Ez, C = e_step(I, view, AW, Sz, s2); R, N = stats(I, view, Ez, C)
        Sz = N.sum(0) / len(I)
        for mode in range(3): update_factor(A, U, mode, R, N)
        s2 = new_s2(I, A @ kron_basis(*U), R, N); path.append(s2)
        Q = [np.linalg.qr(u) for u in U]; U = [q for q, _ in Q]; M = kron_basis(*(r for _, r in Q)); Sz = M @ Sz @ M.T   # 換回正交基底
    W = kron_basis(*U); Ez, _ = e_step(I, view, A @ W, Sz, s2)
    return W, Ez, s2, path

def em_pca(I, view, A, r, iters, rng, s2, cg=5):
    """W 的每個元素都自由，z ~ N(0, I)。M 步的線性方程組太大，用共軛梯度走幾步。"""
    W = np.einsum("vpd,vpk->dk", A, rng.normal(size=(*A.shape[:2], r))); path = []   # 隨機影像的反投影，沒有投影看不到的成分
    W *= np.sqrt(s2 * A.shape[0] * A.shape[1]) / np.linalg.norm(A @ W)               # AWz 的變異數與資料相同
    for _ in range(iters):
        Ez, C = e_step(I, view, A @ W, np.eye(r), s2); R, N = stats(I, view, Ez, C)
        op = lambda X: np.einsum("vpd,vpk->dk", A, np.einsum("vpk,vkl->vpl", A @ X, N), optimize=True)
        g = np.einsum("vpd,vpk->dk", A, R, optimize=True) - op(W); d = g.copy(); gg = np.sum(g * g)
        for _ in range(cg):
            q = op(d); a = gg / np.sum(d * q); W = W + a * d; g = g - a * q; new = np.sum(g * g); d = g + new / gg * d; gg = new
        s2 = new_s2(I, A @ W, R, N); path.append(s2)
    Ez, _ = e_step(I, view, A @ W, np.eye(r), s2); return W, Ez, s2, path
