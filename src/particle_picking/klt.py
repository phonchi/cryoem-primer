"""不用模板：從顯微照片估共變異數，用特徵函數做概似比檢定。"""
import numpy as np
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, GRAY
from _mic import match, micrograph, nms, templates
from _ncc import MASK, conv, fast_ncc

def noise_and_signal_spectra(ys, b=32, step=16):
    """低變異的小塊當雜訊，高變異的小塊扣掉雜訊當粒子。回傳雜訊變異數與徑向訊號功率譜。"""
    w = np.outer(np.hanning(b), np.hanning(b)); w /= np.sqrt((w ** 2).mean())
    P = [np.abs(np.fft.fft2(w * (q - q.mean()))) ** 2 / b ** 2 for y in ys for i in range(0, len(y) - b, step) for j in range(0, len(y) - b, step) for q in [y[i:i + b, j:j + b]]]
    P = np.array(P); f = np.fft.fftfreq(b); R = np.hypot(f[None], f[:, None]); low = (R > 0) & (R < .12)
    o = np.argsort(P[:, low].mean(1)); n = len(P); r = np.round(R * b).astype(int)
    rad = lambda A: np.bincount(r.ravel(), A.ravel()) / np.bincount(r.ravel())
    noise = rad(P[o[:n // 2]].mean(0)); return noise[4:16].mean(), np.maximum(rad(P[o[-n // 20:]].mean(0)) - noise, 0), b

def klt_basis(gamma, b, radius):
    """圓盤內的平穩共變異數 G(x-x') 與它的特徵分解。"""
    f = np.fft.fftfreq(64); k = np.hypot(f[None], f[:, None]) * b
    G = np.real(np.fft.ifft2(np.interp(k, np.arange(len(gamma)), gamma)))                   # 自共變異數
    d = np.arange(-radius, radius + 1); X, Y = np.meshgrid(d, d); m = X ** 2 + Y ** 2 <= radius ** 2; X, Y = X[m], Y[m]
    lam, psi = np.linalg.eigh(G[(Y[:, None] - Y[None]) % 64, (X[:, None] - X[None]) % 64])
    return lam[::-1], psi[:, ::-1], m

def lrt(y, lam, psi, m, s2, rank):
    """½ Σ_j [ λ_j/(σ²(λ_j+σ²)) <ψ_j,y>² − log(1+λ_j/σ²) ]，每個位置一個分數。"""
    F = np.fft.fft2(y); out = np.zeros_like(y); r = m.shape[0] // 2
    for l, p in zip(lam[:rank], psi.T[:rank]):
        h = np.zeros((2 * r + 2,) * 2); h[:-1, :-1][m] = p
        out += .5 * (l / (s2 * (l + s2)) * conv(F, np.roll(h, 1, (0, 1)), len(y)) ** 2 - np.log(1 + l / s2))
    return out

# hide
from _blob import log_score
rng = np.random.default_rng(17); L, n = 512, 60; amp = 2.6; T = templates(10, rng)
data = [micrograph(L, n, rng, amp=amp) for _ in range(6)]; ys = [y for y, _ in data]
s2, gamma, b = noise_and_signal_spectra(ys); lam, psi, m = klt_basis(gamma, b, 11); rank = int((np.cumsum(np.clip(lam, 0, None)) / np.clip(lam, 0, None).sum() < .95).sum()) + 1
inside = lambda c: np.all((c >= 20) & (c < L - 20), 1); res = {}
def add(name, S, xy):
    c, s = nms(S, -np.inf, 22); k = inside(c); res.setdefault(name, []).append((s[k], match(c[k], xy, 7)))
for y, xy in data:
    K = lrt(y, lam, psi, m, s2, rank); add("KLT 概似比", K, xy); add("模板 NCC", fast_ncc(y, T, MASK)[0], xy); add("LoG", log_score(y, [10, 12, 14]), xy)
fig, ax = plt.subplots(1, 4, figsize=(12.4, 3.2), width_ratios=[1, 1.35, 1, 1.3]); AP = {}
ax[0].plot(np.arange(len(gamma)) / b, gamma / s2, color=BLUE); ax[0].set_xlabel("空間頻率（1/像素）"); ax[0].set_title("估到的訊號譜／雜訊譜", fontsize=11); ax[0].set_xlim(0, .3)
def tile(j): a = np.full(m.shape, 0.0); a[m] = psi[:, j]; return a / np.abs(a).max()
show(ax[1], np.block([[tile(i * 4 + j) for j in range(4)] for i in range(3)]), "前 12 個特徵函數", cmap="RdBu_r")
y, xy = data[0]; K = lrt(y, lam, psi, m, s2, rank); show(ax[2], K[:300, :300], "概似比分數", vmin=np.percentile(K, 5), vmax=np.percentile(K, 99.8))
for (nm, q), c in zip(res.items(), [BLUE, ORANGE, GRAY]):
    s = np.concatenate([a for a, _ in q]); ok = np.concatenate([a for _, a in q])[np.argsort(-s)]; tp = np.cumsum(ok); p, r = tp / np.arange(1, len(ok) + 1), tp / (6 * n)
    env = np.maximum.accumulate(p[::-1])[::-1]; AP[nm] = float(np.sum(np.diff(np.r_[0, r]) * env)); ax[3].plot(r, p, color=c, label=f"{nm}，AP {AP[nm]:.2f}")
ax[3].set_xlabel("recall"); ax[3].set_title("precision–recall"); ax[3].legend(fontsize=8.5, loc="lower left"); ax[3].set_ylim(0, 1.02)
save(fig, "klt")
zero = [(ok[s > 0].mean(), ok[s > 0].sum() / n) for s, ok in res["KLT 概似比"]]; zp, zr = np.mean(zero, 0)
print(f"估計的雜訊變異數 {s2:.3f}（真值 1）；保留 {rank} 個特徵函數"); print("平均 precision：" + "，".join(f"{k} {v:.2f}" for k, v in AP.items())); print(f"KLT 用理論門檻 0：precision {zp:.2f}，recall {zr:.2f}")
value(s2=s2, rank=rank, klt=AP["KLT 概似比"], ncc=AP["模板 NCC"], log=AP["LoG"], zp=zp, zr=zr)
