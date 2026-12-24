"""用共用模擬器產生一批有真值的粒子影像。"""
import numpy as np
from _lab import plt, save, show, value, BLUE, ORANGE
from _spa import project, random_rotations, ctf, apply_ctf, add_noise

rng = np.random.default_rng(1)
n, L, pixel = 1000, 64, 3.0
R = random_rotations(n, rng)                            # 取向：SO(3) 上均勻
t = rng.normal(scale=2.0, size=(n, 2))                  # 位移，單位像素
group = rng.integers(0, 8, n)                           # 每張影像來自哪一張顯微照片
defocus = np.linspace(1.0, 2.8, 8)[group]               # 同一張顯微照片共用離焦（µm）
H = np.stack([ctf(L, u, pixel) for u in defocus])

clean = project(R, L)                                   # P_R V
shifted = project(R, L, shifts=t)                       # T_t P_R V
x = apply_ctf(shifted, H)                               # H T_t P_R V
y, sigma = add_noise(x, snr=0.05, rng=rng)              # 觀測影像
print("影像堆疊", y.shape, f"共 {y.size:,} 個數字；未知的姿態參數 {5 * n:,} 個")
print(f"雜訊標準差 {sigma:.2f}，乾淨影像標準差 {x.std():.2f}，實測 SNR = {x.var() / (y - x).var():.3f}")
# hide
value(npix=y.size, npose=5 * n, snr=x.var() / (y - x).var(), sigma=sigma, sx=x.std())
fig, ax = plt.subplots(3, 5, figsize=(10, 6.2))
for r in range(3):
    lp = apply_ctf(y[r], np.exp(-400 * (np.fft.fftfreq(L, 3.0)[None] ** 2 + np.fft.fftfreq(L, 3.0)[:, None] ** 2)))
    for c, (im, tt) in enumerate([(clean[r], "投影 $P_RV$"), (shifted[r], "加位移 $T_tP_RV$"), (x[r], "加 CTF $HT_tP_RV$"),
                                  (y[r], "加雜訊 $y$（SNR 0.05）"), (lp, "低通後的 $y$")]):
        show(ax[r, c], im, tt if r == 0 else "")
save(fig, "forward")
