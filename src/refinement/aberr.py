"""CTF refinement：由殘餘相位估電子束傾斜，由線性化估每顆粒子的離焦。"""
import numpy as np
from _spa import ctf, random_rotations, volume
from _ops import A, disc, freq, ft2, images, molecule
from _lab import plt, save, show, value, BLUE, ORANGE, GRAY

rng = np.random.default_rng(5)
L, n, pixel = 32, 1500, 3.0; mol = molecule(); V = volume(L, *mol); R = random_rotations(n, rng); m = disc(L) > 0
KX, KY = freq(L); s2 = (KX ** 2 + KY ** 2) / (L * pixel) ** 2; r = np.sqrt(KX ** 2 + KY ** 2) / (L / 2)
base = rng.uniform(1.0, 2.0, n); true_dz = rng.normal(scale=0.06, size=n) # 顯微照片的離焦，加上每顆粒子的高度差（µm）
Z = np.stack([KX, KY, (3 * r ** 2 - 2) * KX, (3 * r ** 2 - 2) * KY]) / (L / 2)   # 奇函數：兩項位移、兩項彗差
c_true = np.array([0.0, 0.0, 0.50, -0.30]); phase = np.tensordot(c_true, Z, 1)

H = lambda dz: np.stack([np.fft.fftshift(ctf(L, d)) for d in dz])
X = ft2(images(R, L, mol)); clean = H(base + true_dz) * np.exp(1j * phase) * X; sigma = np.sqrt(np.mean(abs(clean[:, m]) ** 2) / 0.1)
Y = clean + ft2(rng.normal(scale=sigma, size=X.shape)); P = A(V, R)

# 一、反對稱像差：每個頻率先收集 q = Σ (影像)(參考)*，再對相位做加權線性最小平方
ref = H(base) * P
q = np.sum(Y * ref.conj(), 0); w = abs(np.sum(abs(ref) ** 2, 0))
D = Z[:, m].T; W = w[m]
c_hat = np.linalg.solve(D.T @ (W[:, None] * D), D.T @ (W * np.angle(q[m])))

# 二、每顆粒子的離焦：對 dz 做一階展開，解一維最小平方
Yc = Y * np.exp(-1j * np.tensordot(c_hat, Z, 1)); dz, h = np.zeros(n), 0.01
for _ in range(4):
    J = (H(base + dz + h) - H(base + dz - h)) / (2 * h) * P; res = Yc - H(base + dz) * P
    lam = (sigma / 0.06) ** 2                                             # 高度差的先驗：標準差 0.06 µm
    dz = dz + (np.sum((J.conj() * res).real[:, m], 1) - lam * dz) / (np.sum(abs(J[:, m]) ** 2, 1) + lam)
# hide
fig, ax = plt.subplots(1, 4, figsize=(11.6, 2.9), gridspec_kw={"width_ratios": [1, 1, 1, 1.25]}); lim = dict(cmap="RdBu_r", vmin=-.9, vmax=.9)
show(ax[0], np.where(m, phase, 0), "真的相位誤差", **lim); show(ax[1], np.where(m, np.angle(q), 0), "逐頻率量到的相位", **lim); show(ax[2], np.where(m, np.tensordot(c_hat, Z, 1), 0), "四項 Zernike 擬合", **lim)
ax[3].plot(true_dz, dz, ".", ms=3, color=BLUE, alpha=.5); ax[3].plot([-.2, .2], [-.2, .2], color=GRAY, lw=1); ax[3].set_xlabel("真的離焦差（µm）"); ax[3].set_ylabel("估計（µm）"); ax[3].set_xlim(-.2, .2); ax[3].set_ylim(-.2, .2)
save(fig, "aberr")
rho = np.corrcoef(true_dz, dz)[0, 1]; print("像差係數　真值", c_true.tolist(), "　估計", np.round(c_hat, 3).tolist()); print(f"離焦差：相關 {rho:.2f}，修正前標準差 {true_dz.std() * 1000:.0f} nm，修正後 {np.std(dz - true_dz) * 1000:.0f} nm")
value(cx=c_hat[2], cy=c_hat[3], rho=rho, before=true_dz.std() * 1000, after=np.std(dz - true_dz) * 1000, err=abs(c_hat - c_true).max())
