"""局部正規化互相關：核對快速算法，並和未正規化的互相關比較。"""
import numpy as np
from scipy.ndimage import gaussian_filter
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, RED, GRAY
from _mic import BOX, RAD, match, micrograph, nms, prf, templates
from _ncc import MASK, conv, fast_ncc

def slow_ncc(y, t, mask, r, c):
    """定義式：在 (r, c) 裁出視窗，遮罩內去平均再算相關係數。"""
    b = y[r - BOX // 2:r + BOX // 2, c - BOX // 2:c + BOX // 2][mask > 0]; t = t[mask > 0]
    return np.corrcoef(b, t)[0, 1]

# hide
rng = np.random.default_rng(3); L, n = 512, 60
y, xy = micrograph(L, n, rng, amp=3.5, junk=8, ramp=3.0); T = templates(10, rng)
one, _ = fast_ncc(y, T[:1], MASK); pts = rng.integers(BOX, L - BOX, (300, 2))
dif = max(abs(one[r, c] - slow_ncc(y, T[0], MASK, r, c)) for r, c in pts)
film = gaussian_filter(rng.normal(size=(L, L)), 1.2); film *= 2.0 / film.std() * (np.arange(L)[None] > 400)                      # 右側的碳膜：起伏特別大
names = {"cc": "互相關", "cc0": "互相關，模板去平均", "ncc": "局部正規化互相關"}; inside = lambda p: np.all((p >= 20) & (p < L - 20), 1); res = {}
def scores(y):
    F = np.fft.fft2(y - y.mean()); u = lambda t: t / np.linalg.norm(t)
    return {"cc": np.max([conv(F, u(t * MASK), L) for t in T], 0), "cc0": np.max([conv(F, u((t - t[MASK > 0].mean()) * MASK), L) for t in T], 0), "ncc": fast_ncc(y, T, MASK)[0]}
print(f"快速算法與定義式在 300 個位置的最大差距：{dif:.1e}"); print(f"{len(T)} 個模板；取分數最高的 {n} 個，正確的個數\n                      只有亮度梯度   再加上碳膜")
S = [scores(y), scores(y + film)]
for nm in names:
    for i, s in enumerate(S): p, _ = nms(s[nm], -np.inf, 22); p = p[inside(p)][:n]; res[nm, i] = (p, match(p, xy, 7))
    print(f"{names[nm]:<14s}{res[nm, 0][1].sum():10d}{res[nm, 1][1].sum():14d}")
fig, ax = plt.subplots(1, 4, figsize=(12.4, 3.4)); q = gaussian_filter(y + film, 1.5); show(ax[0], q, "顯微照片（低通後）", vmin=np.percentile(q, 1), vmax=np.percentile(q, 99.5))
for a, nm in zip(ax[1:], names):
    s = S[1][nm]; show(a, s, names[nm], vmin=np.percentile(s, 2), vmax=np.percentile(s, 99.8))
    for p, o in zip(*res[nm, 1]): a.add_patch(plt.Circle(p, RAD, fill=False, color=GREEN if o else RED, lw=1.2))
save(fig, "ncc"); value(dif=dif, n=n, T=len(T), **{f"{nm}{i}": int(res[nm, i][1].sum()) for nm in names for i in (0, 1)})
