"""第 10 章共用的算子：投影 A、反投影 A* 與 Toeplitz 核，都用 NUFFT 計算。"""
import finufft
import numpy as np
from _spa import project, volume


def molecule(n=48, width=1.1, radius=10.5, seed=7):
    """一條彎曲的長鏈加三段螺旋，當作有高頻細節的假分子。回傳 (centers, widths, amps)。"""
    rng = np.random.default_rng(seed)
    out, p, d = [], np.zeros(3), np.array([1.0, 0, 0])
    while len(out) < n:
        d = d + 0.9 * rng.normal(size=3); d /= np.linalg.norm(d)
        q = p + 2.3 * d
        if np.linalg.norm(q) > radius or (out and np.min(np.linalg.norm(np.array(out) - q, axis=1)) < 1.8):
            d = rng.normal(size=3); d /= np.linalg.norm(d); p = out[rng.integers(len(out))] if out else p
            continue
        out.append(q); p = q
    c = np.array(out); c -= c.mean(0)
    return c, np.full(n, width), rng.uniform(0.6, 1.4, n)


def images(R, L, mol, batch=100):
    """用閉式解產生乾淨投影，不經過離散密度圖。"""
    return np.concatenate([project(R[i:i + batch], L, None, *mol) for i in range(0, len(R), batch)])


def freq(L):
    k = np.arange(L) - L // 2
    return np.meshgrid(k, k, indexing="xy")


def disc(L):
    """只用半徑小於 L/2 的頻率。"""
    KX, KY = freq(L)
    return (KX ** 2 + KY ** 2 < (L / 2) ** 2).astype(float)


def ft2(y):
    """置中、么正的二維 DFT：白雜訊的變異數不變。"""
    L = y.shape[-1]
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(y, axes=(-2, -1))), axes=(-2, -1)) / L


def points(R, L):
    """每張影像的頻率 (kx, ky) 落在三維的位置 Rᵀ(kx, ky, 0)，單位是弧度。"""
    KX, KY = freq(L)
    p = 2 * np.pi / L * (KX[None, :, :, None] * R[:, None, None, 0, :] + KY[None, :, :, None] * R[:, None, None, 1, :])
    return [np.ascontiguousarray(p[..., j].ravel()) for j in (2, 1, 0)]          # z, y, x


def A(V, R):
    """投影後的二維 Fourier 係數（中央切片）。"""
    L = V.shape[0]
    return finufft.nufft3d2(*points(R, L), V.astype(complex), isign=-1, eps=1e-9, nthreads=2).reshape(-1, L, L) / L


def At(Y, R):
    """A 的伴隨：把切片放回三維，再做反轉換。"""
    L = Y.shape[-1]
    return finufft.nufft3d1(*points(R, L), Y.astype(complex).ravel(), (L, L, L), isign=1, eps=1e-9, nthreads=2).real / L


def toeplitz(W, R):
    """A* W A 的卷積核，在 2L 的格點上做一次 FFT 後儲存。"""
    L = W.shape[-1]
    k = finufft.nufft3d1(*points(R, L), W.astype(complex).ravel(), (2 * L,) * 3, isign=1, eps=1e-9, nthreads=2).real / L ** 2
    k[0] = 0; k[:, 0] = 0; k[:, :, 0] = 0
    return np.fft.fftn(np.fft.ifftshift(k)).real


def apply(K, V):
    """用補零的 FFT 做卷積，等於 A* W A V。"""
    L = V.shape[0]
    return np.fft.ifftn(K * np.fft.fftn(V, (2 * L,) * 3)).real[:L, :L, :L]


def ft3(V):
    return np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(V))) / len(V) ** 1.5


def shells(L):
    k = np.arange(L) - L // 2
    return np.rint(np.sqrt(sum(a ** 2 for a in np.meshgrid(k, k, k, indexing="ij")))).astype(int)


def fsc(U, V):
    """Fourier shell correlation，回傳 0 到 L/2-1 殼。"""
    L = len(U); s = shells(L).ravel(); a, b = ft3(U).ravel(), ft3(V).ravel()
    f = lambda w: np.bincount(s, w)[: L // 2]
    return f((a * b.conj()).real) / np.sqrt(f(abs(a) ** 2) * f(abs(b) ** 2) + 1e-30)


def cg(op, b, iters=30, M=None, tol=1e-8, trace=None):
    """（預條件）共軛梯度，解 op(x) = b。"""
    x = np.zeros_like(b); r = b.copy(); z = r if M is None else M(r); p = z; rz = np.vdot(r, z)
    for _ in range(iters):
        q = op(p); a = rz / np.vdot(p, q)
        x = x + a * p; r = r - a * q
        if trace is not None:
            trace.append((x, np.linalg.norm(r) / np.linalg.norm(b)))
        if np.linalg.norm(r) < tol * np.linalg.norm(b):
            break
        z = r if M is None else M(r); rz, old = np.vdot(r, z), rz
        p = z + rz / old * p
    return x


def shell_filter(V, w):
    """在三維 Fourier 空間逐殼乘上 w[|k|]；超出範圍的角落設為 0。"""
    L = len(V); s = shells(L); g = np.where(s < len(w), w[np.minimum(s, len(w) - 1)], 0)
    return np.fft.fftshift(np.fft.ifftn(np.fft.ifftshift(ft3(V) * g))).real * L ** 1.5


def solve(Y, R, H=None, lam=0.0, iters=30, trace=None):
    """min ||Y - H A V||² + Σ lam(|k|) |V̂(k)|²，用 Toeplitz 核加 CG 求解。"""
    L = Y.shape[-1]; m = disc(L); H = m if H is None else H * m
    H = np.broadcast_to(H, Y.shape)
    K, b = toeplitz(H ** 2, R), At(H * Y, R)
    lam = np.broadcast_to(np.asarray(lam, float), (L // 2,))
    k = np.maximum(np.arange(L // 2), 0.5)
    D = L * np.sum(np.mean(H ** 2, axis=(1, 2))) / m.mean() / (2 * k)         # 每殼的平均資料精度
    one = np.ones(L // 2)                                                     # 未知數限制在半徑 L/2 的 Fourier 球內
    op = lambda x: shell_filter(apply(K, x), one) + (shell_filter(x, lam) if lam.any() else 0)
    M = lambda r: shell_filter(r, 1 / (D + lam))
    return cg(op, shell_filter(b, one), iters, M, trace=trace)
