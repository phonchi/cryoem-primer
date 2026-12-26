"""流程的每個模組。輸入只有影像、CTF 與近似的姿態，不碰真值。"""
import finufft
import numpy as np
from scipy.special import logsumexp
from _ops import disc, freq, ft2, fsc, shells, solve

def noise_spectrum(y, r0):
    """只看半徑 r0 以外的像素，估計雜訊的徑向功率。回傳每個殼層一個值。"""
    L = y.shape[-1]; X, Y = freq(L); m = (np.hypot(X, Y) >= r0).astype(float); b = y * m; b = b - m * (b.sum((1, 2)) / m.sum())[:, None, None]
    P = (abs(ft2(b)) ** 2).mean(0) * L * L / m.sum(); s = np.rint(np.hypot(X, Y)).astype(int)
    p = np.bincount(s.ravel(), P.ravel()) / np.bincount(s.ravel()); p[0] = p[1]; return p      # 扣過平均，第 0 殼幾乎是 0，改用鄰近的殼

def whiten(Y, H, psd):
    """影像與 CTF 同除以雜訊的標準差；之後雜訊是白的，訊號模型仍然成立。"""
    X, Z = freq(Y.shape[-1]); w = 1 / np.sqrt(psd[np.rint(np.hypot(X, Z)).astype(int)]); return Y * w, H * w

def phase(t, L):
    """把中心在 t 的粒子移回原點的相位。"""
    X, Z = freq(L); return np.exp(2j * np.pi / L * (X * t[:, 0, None, None] + Z * t[:, 1, None, None]))

def crop(F, L2):
    """只留低頻：Fourier 空間裁切，等於降取樣。"""
    a = F.shape[-1] // 2 - L2 // 2; return F[:, a:a + L2, a:a + L2]

def slices(V, R, m):
    """密度圖在遮罩 m 內的中央切片係數 (n, m.sum())。"""
    L = len(V); X, Z = freq(L); k = 2 * np.pi / L * np.stack([X[m], Z[m]]); p = np.einsum("am,naj->jnm", k, R[:, :2])
    return finufft.nufft3d2(*(np.ascontiguousarray(p[j].ravel()) for j in (2, 1, 0)), V.astype(complex), isign=-1, eps=1e-5, nthreads=2).reshape(len(R), -1) / L

def rotvec(w):
    a = np.linalg.norm(w, axis=-1)[:, None, None] + 1e-12; K = np.zeros((len(w), 3, 3)); K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -w[:, 2], w[:, 1], -w[:, 0]; K = K - K.transpose(0, 2, 1)
    return np.eye(3) + np.sin(a) / a * K + (1 - np.cos(a)) / a ** 2 * K @ K

def half_plane(L, kmax):
    X, Z = freq(L); return (np.hypot(X, Z) <= min(kmax, L / 2 - 1)) & ((Z > 0) | ((Z == 0) & (X > 0)))

def match_score(Y, H, R, t, V, kmax):
    """匹配濾波的 z 分數：影像裡有這個粒子時明顯大於 0，空框時約為標準常態。"""
    L = len(V); m = half_plane(L, kmax); T = slices(V, R, m) * H[:, m]; D = (Y * phase(t, L))[:, m]
    return np.sqrt(2) * (D * T.conj()).real.sum(1) / np.sqrt((abs(T) ** 2).sum(1))

def two_gaussians(s, iters=200):
    """一維兩成分混合，回傳屬於高分那一群的機率。"""
    mu, sd, w = np.quantile(s, [.05, .7]), np.full(2, s.std() / 2), np.array([.3, .7])
    for _ in range(iters):
        g = np.log(w) - np.log(sd) - (s[:, None] - mu) ** 2 / (2 * sd ** 2); g = np.exp(g - logsumexp(g, 1, keepdims=True)); n = g.sum(0); mu = g.T @ s / n; sd = np.sqrt((g * (s[:, None] - mu) ** 2).sum(0) / n); w = n / n.sum()
    return g[:, mu.argmax()]

def classify(Y, H, R, t, K=2, L2=22, kmax=10, iters=12, lam=5.0, seed=0):
    """姿態固定的 K 類 EM：每張影像對每類的概似 → 加權重建。"""
    Yc, Hc = crop(Y * phase(t, Y.shape[-1]), L2), crop(H, L2); m = half_plane(L2, kmax); g = np.random.default_rng(seed).dirichlet(np.full(K, 4.0), len(Y)); hist = []
    for _ in range(iters):
        V = [solve(Yc * np.sqrt(q)[:, None, None], R, Hc * np.sqrt(q)[:, None, None], lam, iters=8) for q in g.T]
        e = np.stack([-(abs(Yc[:, m] - Hc[:, m] * slices(v, R, m)) ** 2).sum(1) for v in V], 1) + np.log(g.mean(0)); hist.append(logsumexp(e, 1).sum()); g = np.exp(e - logsumexp(e, 1, keepdims=True))
    return g, V, hist

def search(Y, H, R, t, V, step, dt, kmax):
    """目前姿態附近的 27 個旋轉 × 9 個位移，取誤差最小的一組。"""
    L = len(V); m = half_plane(L, kmax); X, Z = freq(L); Ym, Hm = (Y * phase(t, L))[:, m], H[:, m]; k = np.stack([X[m], Z[m]]); best, Rb, tb = np.full(len(R), np.inf), R.copy(), t.copy()
    S = dt * np.stack(np.meshgrid([-1, 0, 1], [-1, 0, 1]), -1).reshape(-1, 2); ph = np.exp(2j * np.pi / L * (S @ k)); yy = (abs(Ym) ** 2).sum(1)
    for w in np.radians(step) * np.stack(np.meshgrid(*[[-1, 0, 1]] * 3, indexing="ij"), -1).reshape(-1, 3):
        Rw = rotvec(w[None]) @ R; T = slices(V, Rw, m) * Hm; c = ((Ym * T.conj()) @ ph.T).real; j = c.argmax(1); e = yy + (abs(T) ** 2).sum(1) - 2 * c[np.arange(len(R)), j]; b = e < best
        best[b], Rb[b], tb[b] = e[b], Rw[b], (t + S[j])[b]
    return Rb, tb

def reconstruct(Y, H, R, t, lam=5.0, iters=12):
    return solve(Y * phase(t, Y.shape[-1]), R, H, lam, iters=iters)

def angle(A, B):
    """兩組旋轉之間的角度（度）。"""
    return np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", A, B) - 1) / 2, -1, 1)))

def resolution(c, L, pix, level):
    """FSC 第一次低於 level 的位置，線性內插，回傳 Å。"""
    i = next((i for i in range(1, len(c)) if c[i] < level), None)
    if i is None: return 2 * pix
    return L * pix / (i - 1 + (c[i - 1] - level) / (c[i - 1] - c[i]))
