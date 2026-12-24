"""局部振幅縮放：讓每個小窗的徑向振幅跟參考一致。"""
import numpy as np
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, RED, GRAY
from _mol import chain, atoms, density, freq2, shells, radial, apply, spread, corr

def locscale(V, R, w, step):
    """V：要處理的圖；R：參考圖；w：窗的邊長（格）；step：窗中心的間隔。"""
    L = len(V); s = shells(w); h = np.hanning(w + 1)[:w]; H = h[:, None, None] * h[None, :, None] * h[None, None, :]
    num, den = np.zeros_like(V), np.zeros_like(V)
    for z in range(0, L - w + 1, step):
        for y in range(0, L - w + 1, step):
            for x in range(0, L - w + 1, step):
                c = (slice(z, z + w), slice(y, y + w), slice(x, x + w)); F = np.fft.fftn(V[c] * H)
                a, r = (np.sqrt(radial(abs(G) ** 2, s, w)) for G in (F, np.fft.fftn(R[c] * H)))
                num[c] += np.fft.ifftn(F * spread(r / np.maximum(a, 1e-9 * a.max() + 1e-30), s)).real * H   # 相位不動，只換徑向振幅
                den[c] += H * H
    return num / np.maximum(den, 1e-3)

# hide
L, pix = 64, 1.1; rng = np.random.default_rng(5); ca = chain(150, rng); x = atoms(ca, rng); left = x[:, 0] < 0; Bl, Br = 50.0, 200.0
T = density(x, L, pix, B=30.0); S = density(x, L, pix, B=np.where(left, Bl, Br)); f2 = freq2(L, pix); lp = np.exp(-(f2 * 3.2 ** 2) ** 4)
V = S + apply(rng.normal(size=(L,) * 3), lp) * S.std() * .12; mask = density(x, L, pix, B=200.0); mask = mask > .05 * mask.max(); g = (np.arange(L) - L // 2) * pix; hl = mask & (g < -3); hr = mask & (g > 3)
glob = lambda B: apply(V, np.exp(B * f2 / 4) * lp); Bs = np.arange(0, 221, 20); cl = [corr(glob(B), T, hl) for B in Bs]; cr = [corr(glob(B), T, hr) for B in Bs]
loc = locscale(V, apply(T, lp), 16, 4)
wrong = density(atoms(chain(150, np.random.default_rng(77)), rng), L, pix, B=30.0); noise = apply(rng.normal(size=(L,) * 3), lp); fake = locscale(noise, apply(wrong, lp), 16, 4); c0, c1 = corr(noise, wrong), corr(fake, wrong)
fig, ax = plt.subplots(1, 5, figsize=(12, 2.9), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.5]}); sl = slice(8, 56); z = int(np.argmax((T * mask).sum((1, 2)))); G = glob(120)
for a, im, t in zip(ax, (T, V, G, loc), ("真值", "左邊清楚、右邊模糊", "全域銳化 120 Å²", "局部縮放")): show(a, im[z, sl, sl], t, vmin=0, vmax=np.percentile(im[z][mask[z]], 99))
ax[4].plot(Bs, cl, color=BLUE, label="左半，全域"); ax[4].plot(Bs, cr, color=ORANGE, label="右半，全域"); ax[4].axhline(corr(loc, T, hl), color=BLUE, ls="--", label="左半，局部"); ax[4].axhline(corr(loc, T, hr), color=ORANGE, ls="--", label="右半，局部"); ax[4].legend(fontsize=8.5); ax[4].set_xlabel("全域銳化的 $B$（Å²）"); ax[4].set_title("與真值的相關")
save(fig, "locscale")
print(f"全域銳化的最佳 B：左半 {Bs[np.argmax(cl)]}，右半 {Bs[np.argmax(cr)]} Å²"); print(f"最佳相關：左 {max(cl):.2f}、右 {max(cr):.2f}；同一個 B 兩邊兼顧最好 {max(np.add(cl, cr))/2:.2f}；局部縮放 {corr(loc,T,hl):.2f}、{corr(loc,T,hr):.2f}")
print(f"純雜訊對一個不相干的參考：縮放前相關 {c0:+.3f}，縮放後 {c1:+.3f}")
value(bl=Bs[np.argmax(cl)], br=Bs[np.argmax(cr)], ml=max(cl), mr=max(cr), both=max(np.add(cl, cr)) / 2, ll=corr(loc, T, hl), lr=corr(loc, T, hr), lm=(corr(loc, T, hl) + corr(loc, T, hr)) / 2, c0=c0, c1=c1)
