"""把影像一張一張放進三維 Fourier 空間。"""
import numpy as np
from _spa import random_rotations, volume
from _ops import disc, freq, fsc, ft2, images, molecule, shell_filter, solve
from _lab import plt, show, steps, value, BLUE, GRAY

rng = np.random.default_rng(12)
L = 32; mol = molecule(); V = volume(L, *mol); R = random_rotations(256, rng)
y = images(R, L, mol); sigma = np.sqrt(y.var() / 5); y = y + rng.normal(scale=sigma, size=y.shape)
Y = ft2(y) * disc(L)

def coverage(R, L):
    """每個 Fourier 體素被多少個取樣點碰到（最近鄰計數）。"""
    KX, KY = freq(L); d = KX ** 2 + KY ** 2 < (L / 2) ** 2; C = np.zeros((L + 1,) * 3)
    q = np.rint(KX[d][None, :, None] * R[:, None, 0] + KY[d][None, :, None] * R[:, None, 1]).astype(int) + L // 2
    np.add.at(C, (q[..., 2].ravel(), q[..., 1].ravel(), q[..., 0].ravel()), 1)
    return C

# hide
T = shell_filter(V, np.ones(16)); s = np.sqrt(sum(a ** 2 for a in np.meshgrid(*[np.arange(L + 1) - L // 2] * 3, indexing="ij")))
frames = []; cur = []; ns = [1, 2, 4, 8, 16, 64, 256]
for n in ns:
    U = solve(Y[:n], R[:n], lam=2 * L, iters=40); C = coverage(R[:n], L); f = fsc(U, V); cur.append(f)
    cov = np.mean(C[(s > 11.5) & (s < 12.5)] > 0); err = np.linalg.norm(U - T) / np.linalg.norm(T)
    fig, ax = plt.subplots(1, 4, figsize=(10.4, 2.75), gridspec_kw={"width_ratios": [1, 1, 1, 1.35]})
    show(ax[0], y[n - 1], f"第 {n} 張影像")
    c = C[:, L // 2]; show(ax[1], np.log1p(c), "kx–kz 平面的取樣數", cmap="Blues", vmin=0, vmax=np.log(60))
    show(ax[2], U[L // 2], "重建的中央切面")
    for g in cur[:-1]: ax[3].plot(np.arange(1, 15), g[1:15], color=GRAY, lw=1, alpha=.5)
    ax[3].plot(np.arange(1, 15), f[1:15], color=BLUE); ax[3].set_ylim(-.15, 1.05); ax[3].set_xlabel("頻率殼層"); ax[3].set_title("和真值的 FSC")
    txt = {1: "一張影像只填滿一個通過原點的平面。平面以外沒有資料，重建沿投影方向拉成長條。", 2: "兩個平面相交於一條線。交線上的係數被量了兩次。"}.get(n, f"{n} 張影像。第 12 殼有 {cov:.0%} 的體素至少被碰到一次。")
    frames.append((fig, txt + f"重建的相對誤差是 {err:.2f}。", [1] if n == 1 else [2, 3, 4] if n < 256 else [5, 6]))
    value(**{f"cov{n}": cov, f"err{n}": err})
steps("insert-steps", frames, """
    # Reconstruct(影像 y[1..n]，已知姿態 R[1..n])
    b ← 0；D ← 0                          三維格點，過取樣兩倍
    for i = 1..n
      Y ← FFT2(y_i)
      每個頻率 k：b 在 R_i' (k,0) 附近加上 H_i(k) Y(k)，D 加上 H_i(k)^2，都用核 φ 分配
    V ← b / (D + σ²/τ²)                   或以 CG 解正規方程式
    return IFFT3(V) / φ 的轉換
    """)
