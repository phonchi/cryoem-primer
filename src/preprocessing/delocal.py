"""離焦把訊號搬到粒子外面：盒子要多大才收得回來？"""
import numpy as np
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, GRAY, PURPLE
from _ctf import CS, LAM, ctf2d, freq

def displacement(k, z):
    """頻率 k 的訊號被搬移的距離（Å）：|∇χ|/2π。"""
    return np.abs(LAM * z * k - CS * LAM ** 3 * k ** 3)

def crop(img, b):
    c = len(img) // 2; return img[c - b // 2:c + b // 2, c - b // 2:c + b // 2]

def flip(img, px, z):
    """相位翻轉：乘上 CTF 的正負號。"""
    k, a = freq(len(img), px)
    return np.real(np.fft.ifft2(np.fft.fft2(np.fft.ifftshift(img)) * np.fft.ifftshift(np.sign(ctf2d(k, a, z, z, 0)))))

# hide
rng = np.random.default_rng(6)
L, px, z, D = 512, 1.5, 20000.0, 100.0                   # 盒子（像素）、像素（Å）、離焦（Å）、粒子直徑（Å）
g = (np.arange(L) - L // 2) * px; rr = np.hypot(g[None], g[:, None]); mask = 1 / (1 + np.exp((rr - D / 2) / 2.0))
k, a = freq(L, px); H = np.fft.ifftshift(ctf2d(k, a, z, z, 0))
boxes = [80, 128, 192, 320]; bins = np.arange(.02, .32, .012); mid = (bins[1:] + bins[:-1]) / 2
def ring(A, B, b):                                       # 圈內 <A, B>
    kb, _ = freq(b, px); c = np.real(np.fft.fft2(A).conj() * np.fft.fft2(B)); c = np.fft.fftshift(c)
    return np.array([c[(kb >= x) & (kb < y)].sum() for x, y in zip(bins[:-1], bins[1:])])
num = {b: 0 for b in boxes}; pre = {b: 0 for b in boxes}; den = 0
for _ in range(60):
    x = rng.normal(size=(L, L)) * mask; y = np.real(np.fft.ifft2(np.fft.fft2(x) * H)); m0 = crop(mask, 512)
    fy = np.fft.fftshift(flip(y, px, z)); fy = np.real(np.fft.ifft2(np.fft.fft2(y) * np.sign(H)))
    den = den + ring(x, fy * mask, L)
    for b in boxes:
        xb, mb = crop(x, b), crop(mask, b); e = np.fft.fftshift(flip(crop(y, b), px, z))
        num[b] = num[b] + ring(xb, e * mb, b) * (L / b) ** 0; pre[b] = pre[b] + ring(xb, crop(fy, b) * mb, b)
# 不同盒子的圈內頻率點數不同，除以點數比
cnt = {b: ring(np.eye(1, b * b).reshape(b, b), np.eye(1, b * b).reshape(b, b), b) for b in boxes + [L]}
keep = {b: num[b] / cnt[b] / (den / cnt[L]) for b in boxes}
fig, ax = plt.subplots(1, 3, figsize=(11, 3.5), width_ratios=[1, 1, 1.35])
p = np.zeros((L, L)); p[L // 2, L // 2] = 1
def ringed(lo, hi): return np.real(np.fft.ifft2(np.fft.fft2(x) * H * np.fft.ifftshift((k > lo) & (k < hi))))
for q, (lo, hi) in zip(ax, [(.03, .06), (.14, .17)]):
    im = crop(ringed(lo, hi), 320); show(q, np.abs(im), f"{1/hi:.0f}–{1/lo:.0f} Å 的訊號", cmap="magma", extent=[-240, 240, -240, 240])
    th = np.linspace(0, 2 * np.pi, 200); q.plot(D / 2 * np.cos(th), D / 2 * np.sin(th), color="white", lw=1.2, ls="--")
    R = D / 2 + displacement((lo + hi) / 2, z); q.plot(R * np.cos(th), R * np.sin(th), color="#7fd4ff", lw=1.2); q.set_xlim(-240, 240); q.set_ylim(-240, 240)
for b, c in zip(boxes, [GRAY, GREEN, BLUE, ORANGE]):
    ax[2].plot(mid, keep[b], color=c, label=f"{b*px:.0f} Å（{b*px/D:.1f} 倍直徑）")
    kc = (b * px - D) / 2 / (LAM * z)
    if kc < .3: ax[2].axvline(kc, color=c, ls=":", lw=1.3)
ax[2].set_ylim(0, 1.1); ax[2].set_xlabel("空間頻率（1/Å）"); ax[2].set_title("裁切後再翻相位，收回的訊號比例"); ax[2].legend(title="盒子邊長", fontsize=8.5, title_fontsize=9, loc="lower left", frameon=True, framealpha=1, edgecolor="none")
save(fig, "delocal")
at = lambda b, r: float(np.interp(1 / r, mid, keep[b]))
for r in (10, 6, 4): print(f"{r:2d} Å 的搬移距離 {displacement(1/r, z):5.0f} Å；收回比例：" + "，".join(f"{b*px:.0f} Å 盒 {at(b, r):.2f}" for b in boxes))
value(d4=displacement(1/4, z), d6=displacement(1/6, z), d10=displacement(.1, z), k80=at(80, 4), k128=at(128, 4), k192=at(192, 4), k320=at(320, 4), box4=D + 2 * displacement(1/4, z), pre=float(np.interp(.25, mid, pre[80] / cnt[80] / (den / cnt[L]))))
