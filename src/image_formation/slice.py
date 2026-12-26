"""Fourier 切片定理：三種從密度圖取切片的方法。"""
import numpy as np
from scipy.ndimage import map_coordinates
import finufft
from _lab import plt, save, show, value
from _spa import project, random_rotations, volume

L = 48; h = L // 2; g = np.arange(L) - h
fftc = lambda a: np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(a)))          # 原點放在中央的 FFT
KX, KY = np.meshgrid(g, g); disk = np.hypot(KX, KY) < h - 1

def slice_interp(V, R, pad, order):
    """補零 pad 倍後做 FFT，再於平面 Rᵀ(kx, ky, 0) 內插。order 0 為最近點，1 為三線性。"""
    m = pad * L; W = np.zeros((m,) * 3); o = m // 2 - h; W[o:o + L, o:o + L, o:o + L] = V
    q = np.stack([KX.ravel(), KY.ravel(), 0 * KX.ravel()]); x, y, z = R.T @ q * pad + m // 2
    F = fftc(W); at = lambda a: map_coordinates(a, [z, y, x], order=order, mode="constant")
    return (at(F.real) + 1j * at(F.imag)).reshape(L, L)

def slice_nufft(V, R):
    """非均勻 FFT：直接在切片的頻率上算和，不需要內插頻譜。"""
    q = 2 * np.pi / L * (R.T @ np.stack([KX.ravel(), KY.ravel(), 0.0 * KX.ravel()]))
    return finufft.nufft3d2(q[2], q[1], q[0], V.astype(complex), isign=-1, eps=1e-10).reshape(L, L)

R = random_rotations(1, np.random.default_rng(4))
truth = fftc(project(R, L)[0])                                              # 解析投影的二維 FFT
V = volume(L); rel = lambda S: np.linalg.norm((S - truth)[disk]) / np.linalg.norm(truth[disk])
res = {"最近點，不補零": slice_interp(V, R[0], 1, 0), "三線性，不補零": slice_interp(V, R[0], 1, 1),
       "三線性，補零 2 倍": slice_interp(V, R[0], 2, 1), "三線性，補零 4 倍": slice_interp(V, R[0], 4, 1), "NUFFT": slice_nufft(V, R[0])}
for name, S in res.items(): print(f"{name}：相對誤差 {rel(S):.2e}")
print(f"方向弄反（用 R 代替 Rᵀ）：{rel(slice_nufft(V, R[0].T)):.2f}")
# hide
value(nn=rel(res["最近點，不補零"]), t1=rel(res["三線性，不補零"]), t2=rel(res["三線性，補零 2 倍"]), t4=rel(res["三線性，補零 4 倍"]), nu=rel(res["NUFFT"]), bad=rel(slice_nufft(V, R[0].T)))
back = lambda S: np.real(np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(S * (np.hypot(KX, KY) < h)))))
fig, ax = plt.subplots(1, 5, figsize=(11, 2.6))
show(ax[0], np.log1p(abs(truth)), "投影的頻譜（對數）", cmap="viridis"); show(ax[1], np.log1p(abs(res["NUFFT"])), "密度圖頻譜的切片", cmap="viridis")
P = project(R, L)[0]
for a, n, t in ((ax[2], "三線性，不補零", "切片反轉換：不補零"), (ax[3], "三線性，補零 2 倍", "補零 2 倍"), (ax[4], "NUFFT", "NUFFT")):
    show(a, back(res[n]), t, vmin=P.min(), vmax=P.max())
save(fig, "slice")
