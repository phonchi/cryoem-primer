"""FFT 找位移、極座標找旋轉，和逐一比較的結果相同嗎？"""
import numpy as np
from _al import PART, align, shift_grid
from _lab import plt, save, show, value, BLUE, ORANGE, RED, GRAY
from _spa import project, random_rotations, rot_z, add_noise

def shift_search(y, a):
    """所有整數循環位移的相關：c(t) = Σ_x y(x) a(x − t)。"""
    c = np.real(np.fft.ifft2(np.fft.fft2(y) * np.conj(np.fft.fft2(a))))
    ty, tx = np.unravel_index(c.argmax(), c.shape); L = len(a)
    return c, ((tx + L // 2) % L - L // 2, (ty + L // 2) % L - L // 2)

# hide
rng = np.random.default_rng(3); L = 48
R0 = random_rotations(1, rng); a = project(R0, L, **PART)[0]
t0 = np.array([[5., -3.]]); psi0 = np.deg2rad(70)
y1, s1 = add_noise(project(R0, L, t0, **PART), 0.2, rng)
c, t = shift_search(y1[0], a)
brute = np.array([[np.sum(y1[0] * np.roll(a, (ty, tx), (0, 1))) for tx in range(L)] for ty in range(L)])
print(f"只有位移：真值 (5, -3)，FFT 找到 {tuple(int(v) for v in t)}；和逐一平移的最大差異 {np.abs(brute - c).max():.1e}")
Y, sig = add_noise(project(rot_z(psi0) @ R0, L, t0, **PART), 0.2, rng)
S = shift_grid(6); psi, th, _ = align(Y, a, S)
print(f"旋轉加位移：真值 70°、(5, -3)，找到 {np.degrees(psi[0]):.0f}°、({th[0,0]:.0f}, {th[0,1]:.0f})；測試 {len(S)} 個位移 × 180 個角度")
value(nshift=len(S), ncand=len(S) * 180)
# 旋轉相關曲線：位移正確與位移差 3 像素
from _al import polar_op
def curve(s, nth=180):
    r = np.arange(.5, L // 2 - 7); P = lambda im, u: (polar_op(L, u, nth, r) @ im.ravel()).reshape(-1, nth)
    p, q = P(Y[0], s), P(a, (0, 0))
    return np.fft.irfft(np.einsum("r,rm,rm->m", r, np.fft.rfft(p), np.fft.rfft(q).conj()), nth)
fig, ax = plt.subplots(1, 5, figsize=(12.6, 2.9), gridspec_kw={"width_ratios": [1, 1, 1.15, 1, 1.7]})
show(ax[0], a, "參考影像"); show(ax[1], y1[0], "移動 (5, −3)，加雜訊")
im = np.fft.fftshift(c); ax[2].imshow(im, extent=[-L/2-.5, L/2-.5, L/2-.5, -L/2-.5], cmap="viridis"); ax[2].plot(*t, "o", mfc="none", mec=RED, ms=11, mew=2)
ax[2].set_title("相關圖 c(t)"); ax[2].set_xlabel("水平位移")
show(ax[3], Y[0], "再轉 70°")
A = np.arange(180) * 2; c1, c2 = curve((5, -3)), curve((2, -3)); m = c1.max()
ax[4].plot(A, c1 / m, color=BLUE, label="位移正確"); ax[4].plot(A, c2 / m, color=ORANGE, label="位移差 3 像素"); ax[4].axvline(70, color=GRAY, ls=":")
ax[4].set_title("旋轉相關曲線"); ax[4].set_xlabel("角度（度）"); ax[4].set_ylim(None, 1.45); ax[4].legend(fontsize=9, loc="upper right")
save(fig, "xcorr")
