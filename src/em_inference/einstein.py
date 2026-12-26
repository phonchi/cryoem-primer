"""Einstein from noise：純雜訊對齊到參考之後平均。"""
import numpy as np
from skimage.data import camera
from skimage.transform import resize
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, GRAY

rng = np.random.default_rng(7); L = 64
ref = resize(camera().astype(float), (L, L), anti_aliasing=True); ref -= ref.mean(); ref /= np.linalg.norm(ref)
F = np.fft.fft2(ref)

def aligned_sum(M, batch=500):
    """每張純雜訊移到和參考互相關最大的位置，再加總。"""
    out = np.zeros((L, L), complex); kx = np.fft.fftfreq(L); peak = 0
    for _ in range(M // batch):
        N = np.fft.fft2(rng.normal(size=(batch, L, L)))
        c = np.real(np.fft.ifft2(N * np.conj(F))).reshape(batch, -1); j = c.argmax(1); peak += c.max(1).sum()
        dy, dx = np.divmod(j, L)
        out += (N * np.exp(2j * np.pi * (dy[:, None, None] * kx[:, None] + dx[:, None, None] * kx[None]))).sum(0)
    return out, peak / M

Ms = [500, 1500, 5000, 20000]; S = np.zeros((L, L), complex); done = 0; imgs, mse = [], []
probe = [(0, 1), (2, 1), (4, 3), (8, 6)]
for M in Ms:
    s, peak = aligned_sum(M - done); S += s; done = M; avg = np.real(np.fft.ifft2(S / M)); imgs.append(avg)
    dphi = np.angle(S * np.conj(F)); mse.append(dphi ** 2)
# hide
cor = [np.corrcoef(a.ravel(), ref.ravel())[0, 1] for a in imgs]; k = np.hypot(np.fft.fftfreq(L)[:, None], np.fft.fftfreq(L)[None]) * L
bands = [(1, 5), (5, 10), (10, 20), (20, 32)]; B = np.array([[m[(k >= a) & (k < b)].mean() for a, b in bands] for m in mse])
amp = np.sum(imgs[-1] * ref); print("不同張數下，平均與參考的相關係數：", {m: round(float(c), 3) for m, c in zip(Ms, cor)}); print(f"平均影像沿參考方向的振幅 {amp:.2f} σ，單張最大相關的平均 {peak:.2f} σ，√(2 log d) = {np.sqrt(2*np.log(L*L)):.2f}")
fig, ax = plt.subplots(1, 6, figsize=(13.4, 2.5), width_ratios=[1, 1, 1, 1, 1, 1.7]); show(ax[0], ref, "參考"); show(ax[1], rng.normal(size=(L, L)), "一張輸入")
for a, i in zip(ax[2:5], (0, 2, 3)): show(a, imgs[i], f"{Ms[i]:,} 張平均")
for j, (a, b) in enumerate(bands): ax[5].loglog(Ms, B[:, j], "o-", ms=4, lw=1.4, label=f"{a}–{b}")
ax[5].loglog(Ms, 60 / np.array(Ms) , ":", color="k", lw=1); ax[5].set_title("相位的平方誤差"); ax[5].set_xlabel("張數"); ax[5].legend(fontsize=8, title="頻率環", title_fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
save(fig, "einstein"); value(c500=cor[0], c5000=cor[2], c20000=cor[3], amp=amp, peak=peak, lim=np.sqrt(2 * np.log(L * L)), r_lo=B[2, 0] / B[3, 0], lo=B[3, 0], hi=B[3, 3])
# show
