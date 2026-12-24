"""銳化放大雜訊；FSC 加權怎麼擋住它。"""
import numpy as np
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, RED, GRAY
from _mol import chain, atoms, density, freq2, shells, radial, fsc, spread, corr

def sharpen(FA, FB, B, L, pix, power):
    """平均兩張半圖，乘 exp(+B s²/4) 與 C_ref 的 power 次方。power=None：不加權也不截斷；0：只截斷。"""
    s = shells(L); c = fsc(FA, FB, s, L)
    below = np.nonzero(c[1:] < 0.143)[0]
    if len(below): c[below[0] + 1:] = 0.0                                  # 第一次低於 0.143 之後都設為 0
    cref = np.sqrt(np.clip(2 * c / (1 + c), 0, 1))
    w = 1.0 if power is None else spread(np.where(c > 0, cref ** power, 0.0), s)
    return np.fft.ifftn((FA + FB) / 2 * np.exp(B * freq2(L, pix) / 4) * w).real

# hide
L, pix, Bt = 64, 1.1, 100.0; rng = np.random.default_rng(11); x = atoms(chain(150, rng), rng); T = density(x, L, pix, B=8.0); f2 = freq2(L, pix); s = shells(L); FS = np.fft.fftn(T) * np.exp(-Bt * f2 / 4)
sig = np.sqrt(radial(abs(FS) ** 2, s, L)[int(L * pix / 3.6)] / L ** 3 * 2.0); FA, FB = (FS + np.fft.fftn(rng.normal(scale=sig, size=(L,) * 3)) for _ in range(2))
box = density(x, L, pix, B=200.0); mask = box > .05 * box.max(); Bs = np.arange(0, 241, 20); names = {None: ("不加權，不截斷", ORANGE), 0: ("只截斷", GRAY), 1: (r"$C_{\rm ref}$", BLUE), 2: (r"$C_{\rm ref}^2$", GREEN)}
cc = {p: [corr(sharpen(FA, FB, B, L, pix, p), T, mask) for B in Bs] for p in names}
fig, ax = plt.subplots(1, 5, figsize=(12, 2.9), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.5]}); z = L // 2; sl = slice(10, 54)
for a, im, t in zip(ax, (density(x, L, pix, B=60.0), sharpen(FA, FB, 0, L, pix, None), sharpen(FA, FB, Bt, L, pix, None), sharpen(FA, FB, Bt, L, pix, 1)), ("真值（低通）", "未銳化", "銳化，不加權不截斷", r"銳化，乘 $C_{\rm ref}$")): show(a, im[z, sl, sl], t, vmin=np.percentile(im, 20), vmax=np.percentile(im[mask], 99.5))
for p, (n, c) in names.items(): ax[4].plot(Bs, cc[p], color=c, label=n)
ax[4].axvline(Bt, color=GRAY, ls=":", lw=1.3); ax[4].set_xlabel("銳化的 $B$（Å²）"); ax[4].set_title("與真值的實空間相關"); ax[4].legend(fontsize=9, loc="center right", bbox_to_anchor=(1, .4))
save(fig, "sharpen")
i = list(Bs).index(100); print("銳化 B          ", *[f"{b:5d}" for b in Bs[::2]])
for p, (n, _) in names.items(): print({None: "不加權，不截斷", 0: "只截斷　　　　", 1: "乘 C_ref　　　", 2: "乘 C_ref²　　"}[p], *[f"{v:5.2f}" for v in cc[p][::2]])
P = lambda im: radial(abs(np.fft.fftn(im)) ** 2, s, L); j = int(L * pix / 3.6); q = [P(sharpen(FA, FB, Bt, L, pix, p))[j] / P(T)[j] for p in (0, 1, 2)]
print(f"3.6 Å 殼層的功率相對於真值：不加權 {q[0]:.1f}，C_ref {q[1]:.2f}，C_ref² {q[2]:.2f}；振幅放大倍率 {np.exp(Bt/4/3.6**2):.1f}，到 Nyquist {np.exp(Bt/4/(2*pix)**2):.0f}")
value(c0=cc[None][0], n=cc[None][i], u=cc[0][i], w1=cc[1][i], w2=cc[2][i], u200=cc[0][list(Bs).index(200)], w200=cc[1][list(Bs).index(200)], best0=Bs[int(np.argmax(cc[0]))], best1=Bs[int(np.argmax(cc[1]))], p0=q[0], p1=q[1], p2=q[2], g=np.exp(Bt / 4 / 3.6 ** 2), gn=np.exp(Bt / 4 / (2 * pix) ** 2))
