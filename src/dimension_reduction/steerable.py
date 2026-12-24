"""把每張影像的所有平面內旋轉都放進 PCA。"""
import numpy as np
from _lab import plt, save, show, value
from _spa import random_rotations, rot_z, project, add_noise, grid

rng = np.random.default_rng(3)
L, n, na = 32, 300, 36
R = random_rotations(n, rng)
angles = 2 * np.pi * np.arange(na) / na
clean = np.concatenate([project(rot_z(a) @ R, L) for a in angles])     # 每個角度都是解析旋轉，沒有內插
X, Y = grid(L)
disk = (X ** 2 + Y ** 2 <= 15 ** 2)
D = clean[:, disk]; D = D - D.mean(0)
w, V = np.linalg.eigh(D.T @ D / len(D)); w, V = w[::-1], V[:, ::-1]
fig, ax = plt.subplots(2, 6, figsize=(10.5, 3.8))
ks = []
for i, a in enumerate(ax.flat):
    im = np.zeros((L, L)); im[disk] = V[:, i]
    th = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    from scipy.ndimage import map_coordinates
    pol = np.array([map_coordinates(im, [16 + r * np.sin(th), 16 + r * np.cos(th)], order=1) for r in range(2, 14)])
    k = int(np.argmax((np.abs(np.fft.rfft(pol, axis=1)) ** 2).sum(0)[:12])); ks.append(k)
    show(a, im, f"{i+1}　k={k}　λ={w[i]:.1f}", cmap="RdBu_r", vmin=-abs(im).max(), vmax=abs(im).max())
    a.title.set_fontsize(9.5)
save(fig, "steerable")
print("前 12 個特徵值：", np.round(w[:12], 2)); print("主要角頻率 k：", ks)
gap = [abs(w[i] - w[i + 1]) / w[i] for i in range(11) if ks[i] == ks[i + 1] > 0]
value(maxgap=100 * float(np.min(gap)), pairs=len(gap))
