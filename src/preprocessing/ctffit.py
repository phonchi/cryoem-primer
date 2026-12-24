"""從功率譜擬合離焦與像散：先一維粗搜，再二維細調，並和 ASPIRE 比較。"""
import tempfile
from pathlib import Path
import mrcfile
import numpy as np
from scipy.ndimage import uniform_filter
from scipy.optimize import minimize
from _lab import plt, save, show, value, BLUE, ORANGE, GRAY, GREEN
from _ctf import ctf2d, freq, mean_periodogram

def fit_ctf(img, px, n=256, kmin=1 / 30, kmax=1 / 5, box=17):
    P, _ = mean_periodogram(img, n)
    k, a = freq(n, px); m = (k > kmin) & (k < kmax)
    A = np.sqrt(P); A = A - uniform_filter(A, box)       # 振幅譜減去平滑背景
    d = A[m] / np.linalg.norm(A[m])
    def score(p):
        c = np.abs(ctf2d(k[m], a[m], p[0], p[1], p[2])); c = c - c.mean()
        return c @ d / np.linalg.norm(c)
    grid = np.arange(4000, 40000, 100.0)                 # 一維粗搜：先當作沒有像散
    cc = np.array([score((z, z, 0)) for z in grid]); z = grid[np.argmax(cc)]
    best = max((minimize(lambda p: -score((p[0] + p[1], p[0] - p[1], p[2])), (z, 500, t), method="Nelder-Mead",
                         options=dict(initial_simplex=[(z, 300, t), (z + 200, 300, t), (z, 800, t), (z, 300, t + .4)], xatol=.01, fatol=1e-7))
                for t in np.arange(-75, 90, 30) * np.pi / 180), key=lambda r: -r.fun)
    s, e, t = best.x
    if e < 0: e, t = -e, t + np.pi / 2                   # (e, t) 與 (-e, t+90°) 是同一個模型
    return s + e, s - e, np.degrees(t) % 180, (grid, cc, A)

# hide
import logging, warnings
logging.disable(logging.CRITICAL); warnings.filterwarnings("ignore")
rng = np.random.default_rng(8)
L, px, true = 1024, 1.5, (18600.0, 17200.0, 35.0)
k, a = freq(L, px)
H = np.fft.ifftshift(ctf2d(k, a, true[0], true[1], np.radians(true[2])) * np.exp(-90 * k ** 2 / 4))
obj = np.real(np.fft.ifft2(np.fft.fft2(rng.normal(size=(L, L))) * np.fft.ifftshift(np.sqrt(1 + 6 * np.exp(-(k / .05) ** 2)))))   # 低頻較強的非晶訊號
bg = np.real(np.fft.ifft2(np.fft.fft2(rng.normal(size=(L, L))) * np.fft.ifftshift(np.sqrt(0.6 / (1 + (k / .04) ** 2)))))        # 非彈性散射等平滑背景
img = np.real(np.fft.ifft2(np.fft.fft2(obj) * H)) + bg + 1.1 * rng.normal(size=(L, L))
du, dv, ang, (grid, cc, A) = fit_ctf(img, px)
with tempfile.TemporaryDirectory() as d:
    import aspire, contextlib, io
    from aspire.ctf import estimate_ctf
    (Path(d) / "in").mkdir(); mrcfile.write(Path(d) / "in/m.mrc", img.astype(np.float32), voxel_size=px)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        r = estimate_ctf(str(Path(d) / "in"), pixel_size=px, cs=2.7, amplitude_contrast=0.1, voltage=300, psd_size=512, g_min=30, g_max=5, output_dir=str(Path(d) / "out"))["m.mrc"]
au, av, aa = r["defocus_u"], r["defocus_v"], (90 - np.degrees(r["defocus_ang"])) % 180      # ASPIRE 的角度從陣列的另一軸量起
if au < av: au, av, aa = av, au, (aa + 90) % 180
print("                 離焦 u（Å） 離焦 v（Å）  u 軸角度（度）")
for n, v in [("真值", true), ("自寫", (du, dv, ang)), (f"ASPIRE {aspire.__version__}", (au, av, aa))]: print(f"{n:<14s}{v[0]:12.0f}{v[1]:12.0f}{v[2]:10.1f}")
n = 256; K, An = freq(n, px); P, M = mean_periodogram(img, n)
fig, ax = plt.subplots(1, 3, figsize=(11, 3.5), width_ratios=[1, 1.2, 1.2])
S = uniform_filter(A, 3); q = 84; c = n // 2; half = S[c - q:c + q, c - q:c + q].copy()
C = np.abs(ctf2d(K, An, du, dv, np.radians(ang)))[c - q:c + q, c - q:c + q]; C = (C - C.mean()) / C.std()
lim = np.percentile(half, [3, 97]); half = np.clip((half - lim.mean()) / (lim[1] - lim[0]) * 2, -1, 1); half[:, q:] = np.clip(C[:, q:] / 1.5, -1, 1)
show(ax[0], half, "左半：資料　右半：擬合", vmin=-1, vmax=1)
ax[1].plot(grid / 1e4, cc, color=BLUE); ax[1].axvline((true[0] + true[1]) / 2e4, color=ORANGE, ls="--", lw=1.4); ax[1].set_xlabel("離焦（µm）"); ax[1].set_title("一維粗搜的相關係數")
bins = np.arange(.03, .21, .003); mid = (bins[1:] + bins[:-1]) / 2
sec = np.abs(np.angle(np.exp(2j * (An - np.radians(35))))) / 2
for t, col, l in [(0, BLUE, "沿離焦 u 軸 ±15°"), (np.pi / 2, ORANGE, "沿離焦 v 軸 ±15°")]:
    s = np.abs(sec - t) < np.radians(15); ax[2].plot(mid, [np.sqrt(P)[s & (K >= x) & (K < y)].mean() for x, y in zip(bins[:-1], bins[1:])], color=col, label=l, lw=1.6)
ax[2].set_xlabel("空間頻率（1/Å）"); ax[2].set_title("振幅譜（未扣背景）"); ax[2].legend(fontsize=9)
save(fig, "ctffit")
value(ver=aspire.__version__, M=M, du=du, dv=dv, ang=ang, au=au, av=av, aa=aa, err=abs((du + dv) / 2 - 17900), aerr=abs((au + av) / 2 - 17900), ast=du - dv, aast=au - av)
