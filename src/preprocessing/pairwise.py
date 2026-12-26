"""兩兩位移的最小平方，和逐影格累加相比，誤差差多少？"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY
from _movie import fshift

def design(T, pairs):
    """每一列是一個方程式 x_j - x_i = b_ij。"""
    A = np.zeros((len(pairs), T))
    for r, (i, j) in enumerate(pairs):
        A[r, i], A[r, j] = -1, 1
    return A

def solve_shifts(b, pairs, T):
    """最小範數解：補上 sum(x)=0，正規矩陣變成 T·I。"""
    A = design(T, pairs)
    x = np.linalg.lstsq(A, b, rcond=None)[0]
    return x - x[0]                                      # 改以第 1 個影格為原點

T = 12
pairs = [(i, j) for i in range(T) for j in range(i + 1, T)]
A = design(T, pairs)
print("A 的大小", A.shape, " 秩", np.linalg.matrix_rank(A), " AᵀA = T·I - 11ᵀ：", np.allclose(A.T @ A, T * np.eye(T) - 1))
# hide
rng = np.random.default_rng(3)
L = 128
f = np.fft.fftfreq(L); KX, KY = np.meshgrid(f, f); K2 = KX ** 2 + KY ** 2
band = (K2 < 0.25 ** 2) & (K2 > 0); kx, ky = 2 * np.pi * KX[band], 2 * np.pi * KY[band]
x = np.real(np.fft.ifft2(np.fft.fft2(rng.normal(size=(L, L))) * np.exp(-60 * K2) * band)); x /= x.std()
G = (2 * np.pi * KX)                                     # 只看 x 方向的推導量
xp2 = np.sum((G ** 2) * np.abs(np.fft.fft2(x)) ** 2) / L ** 2      # ||x'||²
g2 = np.sum((G ** 2) * band)                             # 雜訊微分的能量，每單位變異

def newton(Fi, Fj, d=np.zeros(2), it=5):
    """由真值附近出發找互相關峰值（只研究小誤差時的統計）。"""
    C = Fi.conj() * Fj
    for _ in range(it):
        c = C * np.exp(1j * (kx * d[0] + ky * d[1]))
        g = -np.array([kx @ c.imag, ky @ c.imag]); r = c.real
        H = -np.array([[kx * kx @ r, kx * ky @ r], [kx * ky @ r, ky * ky @ r]])
        d = d - np.linalg.solve(H, g)
    return d

def experiment(sig, reps):
    e_cum, e_ls = [], []
    for _ in range(reps):
        F = np.fft.fft2(x + rng.normal(scale=sig, size=(T, L, L)))[:, band]   # 真位移設為 0，不影響誤差
        m = np.array([newton(F[i], F[j])[0] for i, j in pairs])
        e_ls.append(solve_shifts(m, pairs, T))
        adj = [m[pairs.index((i, i + 1))] for i in range(T - 1)]
        e_cum.append(np.r_[0, np.cumsum(adj)])
    return [np.sqrt(np.mean(np.array(e) ** 2, 0)) for e in (e_cum, e_ls)]

lag = np.arange(T)
fig, ax = plt.subplots(1, 3, figsize=(10.8, 3.2))
s = 0.2                                                  # 理想情形：每對的量測誤差互相獨立
E = rng.normal(scale=s, size=(4000, len(pairs)))
Pm = np.linalg.pinv(A); xs = E @ Pm.T; xs = xs - xs[:, :1]
adj = np.array([pairs.index((i, i + 1)) for i in range(T - 1)])
cu = np.c_[np.zeros(len(E)), np.cumsum(E[:, adj], 1)]
ax[0].plot(lag, cu.std(0), "o", color=ORANGE); ax[0].plot(lag, s * np.sqrt(lag), color=ORANGE, label="逐影格累加")
ax[0].plot(lag, xs.std(0), "s", color=BLUE); ax[0].plot(lag[1:], np.full(T - 1, s * np.sqrt(2 / T)), color=BLUE, label="兩兩最小平方")
ax[0].set_title("每對誤差獨立"); ax[0].set_ylabel("相對第 1 個影格的誤差（像素）"); ax[0].legend(fontsize=9)
res = {}
for a, sig, reps, t in [(ax[1], 1.0, 100, "影格 SNR = 1"), (ax[2], 3.5, 100, "影格 SNR = 0.08")]:
    c, l = experiment(sig, reps)
    vu = sig ** 2 / xp2; vw = sig ** 4 * g2 / xp2 ** 2
    a.plot(lag, c, "o", color=ORANGE); a.plot(lag, np.sqrt((lag > 0) * 2 * vu + lag * vw), color=ORANGE)
    a.plot(lag, l, "s", color=BLUE); a.plot(lag, np.sqrt((lag > 0) * (2 * vu + 2 * vw / T)), color=BLUE)
    a.axhline(np.sqrt(2 * vu), color=GRAY, ls=":", lw=1.4); a.set_title(t); a.set_ylim(0)
    res[sig] = (c[-1], l[1:].mean(), np.sqrt(2 * vu), vw / vu)
    print(f"{t}: 累加到最後一個影格 {c[-1]:.3f}，最小平方 {l[1:].mean():.3f}，共同下限 {np.sqrt(2*vu):.3f}，σw²/σu² = {vw/vu:.2f}")
for a in ax: a.set_xlabel("與第 1 個影格相隔的影格數"); a.set_xticks(range(0, 12, 2))
save(fig, "pairwise")
value(icum=cu.std(0)[-1], ils=xs.std(0)[1:].mean(), hc=res[1.0][0], hl=res[1.0][1], hf=res[1.0][2], lc=res[3.5][0], ll=res[3.5][1], lf=res[3.5][2], hr=res[1.0][3], lr=res[3.5][3])
