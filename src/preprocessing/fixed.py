"""增益誤差在互相關的原點留下假峰，B-factor 可以把它壓下去。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GRAY
from _movie import fshift, specimen

def cross_corr(a, b, B=0.0):
    """回傳互相關圖；峰值在 (b 相對 a 的位移)，原點放在中央。"""
    L = len(a); f = np.fft.fftfreq(L); k2 = f[None] ** 2 + f[:, None] ** 2
    C = np.fft.fft2(a - a.mean()).conj() * np.fft.fft2(b - b.mean()) * np.exp(-2 * B * k2 / 4)
    return np.fft.fftshift(np.real(np.fft.ifft2(C)))     # 兩張各乘一次 exp(-Bk²/4)
# hide
rng = np.random.default_rng(1)
L = 256
clean, _ = specimen(L, 14, rng)
gain = 1 + 0.08 * rng.normal(size=(L, L))                # 偵測器各像素的靈敏度
traj = np.array([[0, 0], [5.0, 0]])
def ref(n):                                              # 用 n 個電子的平場影像估增益
    r = rng.poisson(n * gain); return r / r.mean()
fig, ax = plt.subplots(1, 3, figsize=(10.8, 3.1))
out = {}
y = np.stack([rng.poisson(6 * gain * np.clip(1 + 0.08 * fshift(clean, s), 0, None)) for s in traj]).astype(float)
good = y / ref(20000); bad = y / ref(100)                # 平場劑量不足，參考影像自己帶雜訊
for a, (t, im, B) in zip(ax, [("參考影像很準", good, 0), ("參考影像太吵", bad, 0), ("太吵，加 $B$ = 150 像素²", bad, 150)]):
    c = cross_corr(im[0], im[1], B); m = L // 2; row = c[m, m - 12:m + 13] / np.abs(c[m - 12:m + 13, m - 12:m + 13]).max()
    a.plot(range(-12, 13), row, ".-", color=BLUE); a.axvline(5, color=ORANGE, ls="--", lw=1.4); a.axvline(0, color=GRAY, ls=":", lw=1.4)
    p = np.unravel_index(np.argmax(c[m - 12:m + 13, m - 12:m + 13]), (25, 25)); out[t] = (p[1] - 12, p[0] - 12)
    a.set_title(t); a.set_xlabel("位移（像素）")
ax[0].set_ylabel("互相關（峰值為 1）")
save(fig, "fixed")
print("找到的位移 (x, y)，真值 (5, 0)：")
for t, v in out.items(): print("  ", t.replace("$", ""), "→", tuple(int(q) for q in v))
value(bad=int(out["參考影像太吵"][0]), good=int(out["參考影像很準"][0]), fix=int(list(out.values())[2][0]))
