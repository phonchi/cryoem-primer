"""二維分類的共用工具：合成資料，與旋轉加位移的格點搜尋。"""
import numpy as np
import scipy.sparse as sp
from _spa import CENTERS, WIDTHS, add_noise, project, random_rotations, rot_z

PART = dict(centers=CENTERS * 1.5, widths=WIDTHS * .75)

def shift_grid(tmax):
    g = range(-tmax, tmax + 1); return np.array([(a, b) for b in g for a in g if a * a + b * b <= tmax * tmax])

def make_data(n=1000, K=5, L=40, snr=.1, tmax=2, weights=None, seed=0, views=7):
    """K 個觀看方向；每張影像有隨機的平面內角度與整數位移。"""
    rng = np.random.default_rng(seed); R = random_rotations(K, np.random.default_rng(views))
    z = rng.choice(K, n, p=weights); psi = rng.uniform(0, 2 * np.pi, n); S = shift_grid(tmax); t = S[rng.integers(0, len(S), n)].astype(float)
    X = project(rot_z(psi) @ R[z], L, t, **PART); Y, sigma = add_noise(X, snr, rng)
    return Y.astype(np.float32), z, psi, t, project(R, L, **PART), sigma

class Poses:
    """格點上所有的 g = (ψ, t)。模板 T[k, g] = g·A_k；adjoint 把影像送回參考的座標。"""
    def __init__(self, L, npsi=36, tmax=2):
        g = np.arange(L) - L // 2; X, V = np.meshgrid(g, g); self.L, self.npsi = L, npsi
        self.mask = (np.hypot(X, V) <= L // 2 - 1).ravel()
        self.t = shift_grid(tmax); self.G = npsi * len(self.t)
        self.R = [self._rot(X, V, 2 * np.pi * j / npsi) for j in range(npsi)]
        self.Ri = [self._rot(X, V, -2 * np.pi * j / npsi) for j in range(npsi)]
    def _rot(self, X, V, p):                                     # (R_ψ a)(x) = a(R_ψ⁻¹ x)，雙線性內插
        L = self.L; x = (np.cos(p) * X + np.sin(p) * V + L // 2).ravel(); y = (-np.sin(p) * X + np.cos(p) * V + L // 2).ravel()
        x0, y0 = np.floor(x + 1e-9).astype(int), np.floor(y + 1e-9).astype(int); fx, fy = x - x0, y - y0; r, c, w = [], [], []
        for dx, dy, v in [(0, 0, (1-fx)*(1-fy)), (1, 0, fx*(1-fy)), (0, 1, (1-fx)*fy), (1, 1, fx*fy)]:
            a, b = x0 + dx, y0 + dy; ok = (a >= 0) & (a < L) & (b >= 0) & (b < L)
            r.append(np.flatnonzero(ok)); c.append((b * L + a)[ok]); w.append(v[ok])
        return sp.csr_matrix((np.concatenate(w), (np.concatenate(r), np.concatenate(c))), (L * L, L * L)).astype(np.float32)
    def forward(self, A):
        """A: (K, L, L) → (K, npsi, nt, L, L)"""
        T = np.stack([(M @ A.reshape(len(A), -1).T).T for M in self.R], 1).reshape(len(A), self.npsi, 1, self.L, self.L)
        return np.concatenate([np.roll(T, (ty, tx), (-2, -1)) for tx, ty in self.t], 2)
    def adjoint(self, S):
        """S: (K, npsi, nt, L, L) 的加權影像和 → (K, L, L)，每張都先移回、再轉回。"""
        U = sum(np.roll(S[:, :, j], (-ty, -tx), (-2, -1)) for j, (tx, ty) in enumerate(self.t))
        return sum((M @ U[:, j].reshape(len(U), -1).T).T for j, M in enumerate(self.Ri)).reshape(-1, self.L, self.L)

def register(A, B, P):
    """把每個 A_k 轉、移到最像 B 的某一張；回傳對應的類別、相關係數與擺好的影像。只用來畫圖與評估。"""
    n = P.L ** 2; F = (A.reshape(len(A), -1) * P.mask); F = F - F.sum(1, keepdims=True) / P.mask.sum() * P.mask; F = F / np.linalg.norm(F, axis=1, keepdims=True)
    T = P.forward(B.astype(np.float32)).reshape(-1, n) * P.mask; T = T - T.sum(1, keepdims=True) / P.mask.sum() * P.mask; C = F @ (T / np.linalg.norm(T, axis=1, keepdims=True)).T
    j = C.argmax(1); out = []
    for a, q in zip(A, j):
        g = q % P.G; S = np.zeros((1, P.npsi, len(P.t), P.L, P.L), np.float32); S[0, g // len(P.t), g % len(P.t)] = a; out.append(P.adjoint(S)[0])
    return j // P.G, C.max(1), np.array(out)
