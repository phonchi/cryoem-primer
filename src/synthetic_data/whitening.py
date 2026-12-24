"""從粒子以外的像素估計雜訊頻譜，並和 ASPIRE 的估計比較。"""
import numpy as np
from aspire.noise import AnisotropicNoiseEstimator
from _data import L, make
from _ops import ft2
from _pipe import noise_spectrum, whiten
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY

d = make(n=1500); true = d["psd"](np.arange(20.)); K = np.fft.fftshift(np.fft.fftfreq(L) * L); r = np.hypot(*np.meshgrid(K, K)); s = np.rint(r).astype(int)
radial = lambda P: (np.bincount(s.ravel(), P.ravel()) / np.bincount(s.ravel()))[:20]
est = {r0: noise_spectrum(d["y"], r0)[:20] for r0 in (0, 10, 17)}           # r0 = 0：整張影像都當背景
noise = d["y"] - d["clean"]; true = radial((abs(ft2(noise)) ** 2).mean(0))  # 真雜訊的頻譜，只用來評分
A = AnisotropicNoiseEstimator(d["src"], bg_radius=17 / (L / 2)).filter.evaluate_grid(L); A = radial(np.asarray(A)); A = A * true[8:].sum() / A[8:].sum()
q = slice(2, 20); err = {k: np.mean(abs(v[q] / true[q] - 1)) * 100 for k, v in est.items()}; ea = np.mean(abs(A[q] / true[q] - 1)) * 100
Yw, _ = whiten(ft2(noise), d["H"], noise_spectrum(d["y"], 17)); after = radial((abs(Yw) ** 2).mean(0))
# hide
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4)); x = np.arange(20); ax[0].plot(x[1:], true[1:], "k", lw=2, label="真雜訊"); [ax[0].plot(x[1:], est[k][1:], "o-", ms=4, color=c, label=l) for k, c, l in ((0, ORANGE, "整張影像"), (17, BLUE, "半徑 17 以外"))]; ax[0].plot(x[1:], A[1:], "--", color=GREEN, label="ASPIRE"); ax[0].set_yscale("log"); ax[0].set_xlabel("殼層"); ax[0].set_title("雜訊功率"); ax[0].legend(fontsize=9)
ax[1].plot(x[1:], true[1:] / true[1:].mean(), color=GRAY, label="白化前"); ax[1].plot(x[1:], after[1:], color=BLUE, label="白化後"); ax[1].axhline(1, color="k", ls=":", lw=1); ax[1].set_ylim(0, None); ax[1].set_xlabel("殼層"); ax[1].set_title("雜訊功率（白雜訊 = 1）"); ax[1].legend(fontsize=9); save(fig, "whitening")
print("估計用的像素　平均相對誤差（第 2–19 殼）"); [print(f"  半徑 {k:2d} 以外　{v:.1f}%") for k, v in err.items()]; print(f"  ASPIRE　　　 {ea:.1f}%"); print("白化後的功率（殼 1, 2, 4, 8, 16）", after[[1, 2, 4, 8, 16]].round(2).tolist()); value(e0=err[0], e10=err[10], e17=err[17], ea=ea, a1=after[1], a2=after[2], a8=after[8], a16=after[16], ratio=true[1] / true[19])
