"""方框太小，CTF 的振盪取樣不足，推到外面的訊號會繞回來。"""
import numpy as np
from _lab import plt, save, show, value, BLUE, ORANGE, RED
from _spa import ctf

px, lam, Cs = 1.5, 0.01969, 2.7e7
def spread(dz_um, d):
    """頻率 1/d 的訊號被 CTF 推離原位的距離（Å）：|χ'(s)| / 2π。"""
    s = 1 / d; return abs(lam * dz_um * 1e4 * s - Cs * lam ** 3 * s ** 3)

def apply(L, dz):
    """在 L×L 的方框中央放一個直徑 60 Å 的測試物體，套上 CTF 後取中央 48×48。"""
    g = np.arange(L) - L // 2; X, Y = np.meshgrid(g, g)
    obj = np.exp(-(X ** 2 + Y ** 2) / 2) + np.exp(-((X - 12) ** 2 + (Y - 6) ** 2) / 2) + np.exp(-((X + 9) ** 2 + (Y - 13) ** 2) / 2)
    out = np.real(np.fft.ifft2(np.fft.fft2(np.fft.ifftshift(obj)) * ctf(L, dz, px, B=0)))
    c = slice(L // 2 - 24, L // 2 + 24); return np.fft.fftshift(out)[c, c]

for dz, d in [(1.0, 3.5), (2.2, 3.5), (2.2, 3.0)]: print(f"離焦 {dz} µm，{d} Å 的訊號：推離 {spread(dz, d):.0f} Å")
ref = apply(1024, 2.0); err = {}
for L in (48, 96, 160, 256, 384):
    err[L] = np.linalg.norm(apply(L, 2.0) - ref) / np.linalg.norm(ref); print(f"方框 {L:4d} 像素（{L * px:.0f} Å）：中央區域的相對誤差 {err[L]:.4f}")
# hide
value(a=spread(2.2, 3.5), nyq=spread(2.0, 3.0), **{f"e{L}": e for L, e in err.items()})
fig, ax = plt.subplots(1, 4, figsize=(10.5, 2.9), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.4]))
v = dict(vmin=ref.min(), vmax=ref.max()); show(ax[0], ref, "方框 1024", **v); show(ax[1], apply(96, 2.0), "方框 96", **v); show(ax[2], apply(48, 2.0), "方框 48", **v)
ax[3].semilogy(list(err), list(err.values()), "o-", color=BLUE); ax[3].set_xlabel("方框邊長（像素）"); ax[3].set_title("中央區域的相對誤差")
save(fig, "box")
