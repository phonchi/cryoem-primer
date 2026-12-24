"""用 scikit-image 的 J-invariant 工具，只看含雜訊影像來選去雜訊強度。"""
import numpy as np
import skimage
from skimage.restoration import denoise_invariant, denoise_tv_chambolle
from _den import views, colored

def scan(y, x, weights):
    """每個強度：自監督損失（看得到）與真實誤差（看不到）。"""
    g = [denoise_invariant(y, denoise_tv_chambolle, stride=4, denoiser_kwargs={"weight": w}) for w in weights]
    return [np.mean((a - y) ** 2) for a in g], [np.mean((a - x) ** 2) for a in g]

# hide
from _lab import plt, save, value, BLUE, GREEN
rng = np.random.default_rng(6); s = 2.0; X = views(6, rng, L=48); ws = np.array([.5, 1, 1.5, 2, 3, 4, 6, 9, 14])
fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.3)); print("scikit-image", skimage.__version__)
for a, (k, nm) in zip(ax, (("w", "白雜訊"), ("c", "相鄰像素相關的雜訊"))):
    Y = X + (s * rng.normal(size=X.shape) if k == "w" else colored(X.shape, s, rng))
    L, R = np.mean([scan(y, x, ws) for y, x in zip(Y, X)], 0)
    a.plot(ws, L - s * s, "s--", color=BLUE, label="自監督損失 − σ²"); a.plot(ws, R, "o-", color=GREEN, label="真實誤差")
    a.set_xscale("log"); a.set_xticks([.5, 1, 2, 4, 9], ["0.5", "1", "2", "4", "9"]); a.minorticks_off()
    a.set_title(nm); a.set_xlabel("總變差去雜訊的強度")
    i, j = int(np.argmin(L)), int(np.argmin(R))
    print(f"{nm}：損失選 {ws[i]:g}（誤差 {R[i]:.3f}），真正最好的是 {ws[j]:g}（誤差 {R[j]:.3f}）")
    value(**{f"{k}_pick": ws[i], f"{k}_best": ws[j], f"{k}_rp": R[i], f"{k}_rb": R[j]})
ax[0].set_ylabel("每像素"); ax[0].legend(fontsize=9)
save(fig, "calibrate")
