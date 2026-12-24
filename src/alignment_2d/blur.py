"""對齊誤差如何模糊平均影像：位移與角度各自的衰減。"""
import numpy as np
from _al import polar_op
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, GRAY
from _spa import project, random_rotations, rot_z

rng = np.random.default_rng(1); L, n = 64, 4000
R0 = random_rotations(1, rng)
W = np.array([2.2, 1.5, 1.6, 1.4, 1.2, 1.3]); C = 1.9 * np.array([[0, 0, 0], [7, 1, 2], [-5, 5, -2], [-3, -7, 3], [3, 6, 6], [4, -5, -6.0]])
img = lambda R, s=None: project(R, L, s, centers=C, widths=W)
a = img(R0)[0]; R = np.repeat(R0, n, 0)
s_t, s_psi = 1.0, np.deg2rad(6)
A1 = img(R, rng.normal(scale=s_t, size=(n, 2))).mean(0)                       # 每個方向的位移誤差 1 像素
A2 = img(rot_z(rng.normal(scale=s_psi, size=n)) @ R).mean(0)                  # 角度誤差 6°
# 位移：比較 Fourier 係數
F0, F1 = np.fft.fft2(a), np.fft.fft2(A1); f = np.hypot(*np.meshgrid(np.fft.fftfreq(L), np.fft.fftfreq(L)))
b = np.round(f * L).astype(int); ks = np.arange(1, 24)
g1 = np.array([np.real(np.sum(F1[b == k] * F0[b == k].conj())) / np.sum(np.abs(F0[b == k]) ** 2) for k in ks]); th1 = np.exp(-2 * np.pi ** 2 * s_t ** 2 * (ks / L) ** 2)
# 旋轉：比較每個半徑上的角向 Fourier 係數
nth, r = 256, np.arange(.5, 30); P = lambda im: np.fft.rfft((polar_op(L, (0, 0), nth, r) @ im.ravel()).reshape(-1, nth))
p0, p2 = P(a), P(A2); m = np.arange(0, 25)
g2 = np.real(np.sum(r[:, None] * p2 * p0.conj(), 0) / np.sum(r[:, None] * np.abs(p0) ** 2, 0))[m]; th2 = np.exp(-m ** 2 * s_psi ** 2 / 2)
# hide
print("位移誤差  1/6 像素⁻¹：理論 %.2f　1/3 像素⁻¹：理論 %.2f" % tuple(np.exp(-2 * np.pi ** 2 / q ** 2) for q in (6, 3)))
i = np.argmin(abs(ks / L - 1 / 6)); print(f"模擬：頻率 {ks[i]}/{L} 像素⁻¹ 保留 {g1[i]:.2f}（理論 {th1[i]:.2f}）")
print(f"角度誤差  第 5 角頻率保留 {g2[5]:.2f}（理論 {th2[5]:.2f}），第 10 保留 {g2[10]:.2f}（理論 {th2[10]:.2f}）")
value(t6=np.exp(-2 * np.pi ** 2 / 36), t3=np.exp(-2 * np.pi ** 2 / 9), g5=g2[5], h5=th2[5], g10=g2[10], h10=th2[10],
      maxd1=np.abs(g1 - th1).max(), B1=8 * np.pi ** 2)
fig, ax = plt.subplots(1, 5, figsize=(12.8, 2.9), gridspec_kw={"width_ratios": [1, 1, 1, 1.45, 1.45]})
for x, im, t in zip(ax, (a, A1, A2), ("完全對齊", "位移誤差 1 像素", "角度誤差 6°")): show(x, im, t, vmin=a.min(), vmax=a.max())
ax[3].plot(ks / L, g1, "o", ms=4, color=BLUE, label="模擬"); ax[3].plot(ks / L, th1, color=ORANGE, label="理論"); ax[3].set_xlabel("空間頻率（像素⁻¹）"); ax[3].set_title("位移：保留的振幅"); ax[3].legend(fontsize=9)
ax[4].plot(m, g2, "o", ms=4, color=BLUE, label="模擬"); ax[4].plot(m, th2, color=ORANGE, label="理論"); ax[4].set_xlabel("角頻率 m"); ax[4].set_title("旋轉：保留的振幅"); ax[4].legend(fontsize=9)
save(fig, "blur")
