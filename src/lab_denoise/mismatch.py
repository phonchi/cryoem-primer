"""訓練時的雜訊模型寫錯，代價多大？高斯白雜訊、從背景估的雜訊、真實雜訊。"""
import numpy as np
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, RED, GRAY
from _den import views, offsets, fit, apply, atoms

def spectrum(b):
    """由沒有粒子的背景小圖估計雜訊功率譜（週期圖平均）。"""
    return np.mean(abs(np.fft.fft2(b)) ** 2, 0) / b[0].size

def synthesize(P, shape, rng):
    """依功率譜產生新的雜訊。這裡的產生器只學二階統計，GAN 想學的是整個分布。"""
    return np.fft.ifft2(np.fft.fft2(rng.normal(size=shape)) * np.sqrt(P)).real

# hide
rng = np.random.default_rng(10); L, s = 48, 2.0; off = offsets(4); f = np.fft.fftfreq(L); k = np.hypot(f[:, None], f[None])
Pt = 1 / (.12 + k) ** 1.6; Pt *= s ** 2 / Pt.mean()                                # 真實雜訊：低頻強
real = lambda sh: synthesize(Pt, sh, rng)
train = np.concatenate([views(130, rng, mol=atoms(70, 11, seed=q)) for q in (21, 22, 23)]); test = views(250, rng); yt = test + real(test.shape)
cs = [.25, .5, 1, 2, 4, 8]; risk = lambda gen: np.mean((apply(fit(train + gen(train.shape), train, off), yt, off) - test) ** 2)
b0 = real((8, L, L)); Pb = spectrum(b0)                                            # 只用 8 張背景小圖
gens = {"白雜訊": lambda c: lambda sh: (c * Pb.mean()) ** .5 * rng.normal(size=sh), "背景估計的雜訊": lambda c: lambda sh: synthesize(c * Pb, sh, rng)}
E = {k: [risk(g(c)) for c in cs] for k, g in gens.items()}; o0 = risk(real)
fig, ax = plt.subplots(1, 4, figsize=(11.5, 3.0), gridspec_kw={"width_ratios": [1.9, 1, 1, 1]})
for (k, e), c in zip(E.items(), (RED, BLUE)): ax[0].semilogx(cs, e, "o-", color=c, label=k)
ax[0].axhline(o0, color=GREEN, ls=":", label="用真實雜訊訓練"); ax[0].set_xticks(cs, cs); ax[0].minorticks_off(); ax[0].set_xlabel("訓練雜訊的變異數 ÷ 真實值"); ax[0].set_ylabel("測試影像每像素誤差"); ax[0].legend(fontsize=9); ax[0].set_ylim(0)
bg = gens["背景估計的雜訊"](1)
W = fit(train + s * rng.normal(size=train.shape), train, off); B = fit(train + bg(train.shape), train, off); v = dict(vmin=test[4].min(), vmax=test[4].max())
show(ax[1], test[4], "乾淨影像", **v); show(ax[2], apply(W, yt, off)[4], "用白雜訊訓練", **v); show(ax[3], apply(B, yt, off)[4], "用背景雜訊訓練", **v)
save(fig, "mismatch")
# 公式核對：逐頻率的 Wiener 濾波，多出來的誤差 = Σ (w' − w*)² (S + P)
S = np.mean([np.mean(abs(np.fft.fft2(views(200, rng))) ** 2, 0) for _ in range(15)], 0) / L ** 2; wa, wb = S / (S + s * s), S / (S + Pt)
S1 = np.mean(abs(np.fft.fft2(test)) ** 2, 0) / L ** 2; F = np.fft.fft2(yt); r = lambda w: np.mean((np.fft.ifft2(F * w).real - test) ** 2)
print(f"用真實雜訊訓練 {o0:.3f}；用白雜訊訓練 {E['白雜訊'][2]:.3f}；用背景估計的雜訊 {E['背景估計的雜訊'][2]:.3f}；白雜訊的變異數怎麼調，最好是 {min(E['白雜訊']):.3f}（真實值的 {cs[int(np.argmin(E['白雜訊']))]:g} 倍）\n逐頻率 Wiener 多出的誤差：模擬 {r(wa) - r(wb):.4f}，公式 {np.mean((wa - wb) ** 2 * (S + Pt)):.4f}")
value(orc=o0, white=E['白雜訊'][2], wbest=min(E['白雜訊']), cbest=cs[int(np.argmin(E['白雜訊']))], plow=(S * Pt).sum() / S.sum() / s ** 2, bg=E['背景估計的雜訊'][2], ex=r(wa) - r(wb), th=np.mean((wa - wb) ** 2 * (S + Pt)))
