"""迭代位移校正：每個影格對齊到其餘影格的總和。"""
import numpy as np
from _lab import plt, save, show, steps, value, BLUE, ORANGE, GREEN, GRAY, RED
from _align import align
from _movie import expose, specimen


rng = np.random.default_rng(7)
L, T, px, dose = 384, 12, 2.0, 1.2                       # 每個影格 1.2 e/Å²，像素 2 Å
clean, xy = specimen(L, 40, rng, pixel=px, defocus=1.5)
t = np.arange(T)
true = np.c_[9 * (1 - np.exp(-t / 3.0)), -4 * (1 - np.exp(-t / 2.0)) + 0.25 * t]
mov = expose(clean, true, dose * px ** 2, 0.07, rng)
tr = []; est, summed = align(mov, trace=tr)
raw = mov.sum(0) - mov.sum(0).mean()
rm = lambda e: np.sqrt(np.mean(np.sum((e - true - (e - true).mean(0)) ** 2, 1)))
errs = [rm(np.zeros((T, 2)))] + [rm(a) for a, _ in tr]
print("每輪的軌跡誤差（像素，扣掉整體平移）：", np.round(errs, 3))
def spec(im):
    return np.fft.fftshift(np.abs(np.fft.fft2(im * np.outer(np.hanning(L), np.hanning(L)))) ** 2)
f = np.fft.fftshift(np.fft.fftfreq(L, px)); R = np.hypot(f[None], f[:, None])
bins = np.arange(0.01, 0.25, 0.004); mid = (bins[1:] + bins[:-1]) / 2
rad = lambda P: np.array([P[(R >= a) & (R < b)].mean() for a, b in zip(bins[:-1], bins[1:])]) / mov.sum()
fig, ax = plt.subplots(1, 3, figsize=(10.8, 3.3), width_ratios=[1, 1, 1.35])
from scipy.ndimage import uniform_filter
for a, im, ti in [(ax[0], raw, "直接相加"), (ax[1], summed, "校正後相加")]:
    P = uniform_filter(np.log(spec(im)), 5); m = L // 2; q = 95
    show(a, P[m - q:m + q, m - q:m + q], ti, vmin=np.percentile(P, 5), vmax=np.percentile(P, 99.7))
A, C = rad(spec(raw)), rad(spec(summed)); un = np.mean(np.outer(np.hanning(L), np.hanning(L)) ** 2)
ax[2].plot(mid, A / un, color=ORANGE, label="直接相加"); ax[2].plot(mid, C / un, color=BLUE, label="校正後相加"); ax[2].axhline(1, color=GRAY, ls=":", lw=1.4)
ax[2].set_xlim(0.02, 0.2); ax[2].set_ylim(0.8, 3.2); ax[2].set_xlabel("空間頻率（1/Å）"); ax[2].set_ylabel("功率／散粒雜訊"); ax[2].legend(fontsize=9)
save(fig, "align")
value(e0=errs[0], e1=errs[1], elast=errs[-1], n=len(tr), n0=float(dose * px ** 2))
# 逐步動畫
frames = []; cx, cy = xy[np.argmin(np.hypot(*(xy - L // 2).T))]; cx = np.clip(cx, 60, L - 60); cy = np.clip(cy, 60, L - 60)
k = np.fft.fftfreq(L); F = np.fft.fft2(mov - mov.mean((1, 2), keepdims=True)); kk = k[None] ** 2 + k[:, None] ** 2
def summ(x):
    G = F * np.exp(2j * np.pi * (k[None, None, :] * x[:, 0, None, None] + k[None, :, None] * x[:, 1, None, None]))
    s = np.real(np.fft.ifft2(G.sum(0) * np.exp(-40 * kk))); return s[cy - 60:cy + 60, cx - 60:cx + 60]
xs = [np.zeros((T, 2))] + [a for a, _ in tr]
for i, x in enumerate(xs[:5]):
    fig, ax = plt.subplots(1, 3, figsize=(9, 3))
    show(ax[0], summ(x), "目前的總和（局部放大）")
    ax[1].plot(*true.T, "o-", color=GRAY, ms=4, label="真實軌跡"); ax[1].plot(*x.T, "s-", color=BLUE, ms=4, label="目前估計")
    ax[1].set_xlim(-1, 10.5); ax[1].set_ylim(1, -5); ax[1].set_title("位移（像素）"); ax[1].legend(fontsize=8, loc="lower left")
    ax[2].semilogy(range(i + 1), errs[:i + 1], "o-", color=RED); ax[2].set_xlim(-.3, 4.3); ax[2].set_ylim(0.01, 10); ax[2].set_title("軌跡誤差（像素）"); ax[2].set_xlabel("輪數")
    txt = "還沒校正，所有位移設為 0，直接相加。總和是模糊的，但已經帶有低頻的訊號。" if i == 0 else \
        f"第 {i} 輪：每個影格輪流和其餘 {T-1} 個影格的總和做互相關，更新全部位移後重算總和。軌跡誤差 {errs[i]:.3f} 像素，這一輪的最大修正量 {tr[i-1][1]:.3f} 像素。"
    frames.append((fig, txt, [1] if i == 0 else [3, 4, 5, 6, 7]))
steps("align-steps", frames, """
    # AlignMovie(影格 F[1..T], B)
    x[i] ← 0，所有 i
    repeat
      S ← Σ 移回原位的 F[i]
      for each i
        d[i] ← 互相關(S - F[i], F[i]) 的峰值，兩邊都乘 B-factor
      x ← x + d
      x ← x - x[1]        // 固定參考點
    until 最大修正量小於門檻
    return x, S
    """)
