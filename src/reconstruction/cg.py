"""共軛梯度：逐步看誤差，並比較有沒有預條件。"""
import numpy as np
from _spa import random_rotations, rot_z, volume
from _ops import At, disc, fsc, ft2, images, molecule, shell_filter, solve, toeplitz, apply, cg
from _lab import plt, save, show, steps, value, BLUE, ORANGE, GREEN, GRAY

rng = np.random.default_rng(9)
L, n = 32, 500; mol = molecule(); V = volume(L, *mol); T = shell_filter(V, np.ones(16))
err = lambda U: np.linalg.norm(U - T) / np.linalg.norm(T)

def data(R, snr):
    y = images(R, L, mol); s = np.sqrt(y.var() / snr)
    return ft2(y + rng.normal(scale=s, size=y.shape)) * disc(L), s

def run(Y, R, precond, iters):
    """回傳每次迭代的（影像，相對殘差）。"""
    K, b = toeplitz(np.repeat(disc(L)[None], len(R), 0), R), At(Y, R); tr = []
    k = np.maximum(np.arange(L // 2), .5); D = len(R) * L / (2 * k)
    M = (lambda r: shell_filter(r, 1 / D)) if precond else None
    one = np.ones(L // 2)                                # 未知數限制在半徑 L/2 的 Fourier 球內
    cg(lambda x: shell_filter(apply(K, x), one), shell_filter(b, one), iters, M, 1e-12, tr)
    return tr

# hide
Ru = random_rotations(n, rng)
tilt = np.arccos(1 - rng.uniform(0, 1 - np.cos(np.radians(50)), n)); c, s = np.cos(tilt), np.sin(tilt); o, i = 0 * c, 0 * c + 1
Rc = rot_z(rng.uniform(0, 2 * np.pi, n)) @ np.stack([np.stack([c, o, -s], -1), np.stack([o, i, o], -1), np.stack([s, o, c], -1)], 1) @ rot_z(rng.uniform(0, 2 * np.pi, n))
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.4)); out = {}
for R, nm, ls in ((Ru, "投影方向均勻", "-"), (Rc, "只有 50° 圓錐內的方向", "--")):
    Y, sg = data(R, 2)
    for pc, col in ((False, ORANGE), (True, BLUE)):
        tr = run(Y, R, pc, 40); out[nm, pc] = tr
        ax[0].semilogy(range(1, len(tr) + 1), [t[1] for t in tr], ls, color=col, label=nm + ("，預條件" if pc else ""))
        ax[1].plot(range(1, len(tr) + 1), [err(t[0]) for t in tr], ls, color=col)
ax[0].set_xlabel("迭代次數"); ax[0].set_ylabel("相對殘差"); ax[0].legend(fontsize=8.5); ax[1].set_xlabel("迭代次數"); ax[1].set_ylabel("和真值的相對誤差"); ax[1].set_ylim(.1, 1.0)
save(fig, "cg")
it = lambda tr: next((j + 1 for j, t in enumerate(tr) if t[1] < 1e-4), 99)
r = {k: it(v) for k, v in out.items()}; print("殘差降到萬分之一所需的迭代次數"); [print(f"  {k[0]}{'，預條件' if k[1] else ''}：{v if v < 99 else '超過 40'}") for k, v in r.items()]
ec = [err(t[0]) for t in out["只有 50° 圓錐內的方向", True]]; print(f"圓錐方向、預條件：誤差最低 {min(ec):.2f}（第 {int(np.argmin(ec)) + 1} 次），第 40 次 {ec[-1]:.2f}")
value(u0=r["投影方向均勻", False], u1=r["投影方向均勻", True], c0=r["只有 50° 圓錐內的方向", False], c1=r["只有 50° 圓錐內的方向", True], cmin=min(ec), cat=int(np.argmin(ec)) + 1, cend=ec[-1])
tr = out["投影方向均勻", False]; frames = []; pick = [1, 2, 3, 5, 8, 12, 20, 40]
for j in pick:
    j0 = min(j, len(tr)) - 1; U = tr[j0][0]
    fig, a = plt.subplots(1, 4, figsize=(10.6, 2.8), gridspec_kw={"width_ratios": [1, 1, 1.3, 1.3]})
    show(a[0], U[16], f"第 {j0 + 1} 次迭代", vmin=-.2 * T.max(), vmax=T.max()); show(a[1], U[16] - T[16], "減去真值", cmap="RdBu_r", vmin=-.6 * T.max(), vmax=.6 * T.max())
    a[2].plot(range(1, 16), fsc(U, V)[1:], color=BLUE); a[2].set_ylim(-.1, 1.05); a[2].set_title("和真值的 FSC"); a[2].set_xlabel("頻率殼層")
    a[3].plot(range(1, j0 + 2), [err(t[0]) for t in tr[: j0 + 1]], "o-", ms=3, color=ORANGE); a[3].set_xlim(0, 41); a[3].set_ylim(.15, 1); a[3].set_title("相對誤差"); a[3].set_xlabel("迭代次數")
    frames.append((fig, f"第 {j0 + 1} 次迭代：相對殘差 {tr[j0][1]:.1e}，和真值的誤差 {err(U):.2f}。" + {1: "第一步只是把反投影乘上一個常數，所以很模糊。", 5: "低頻先收斂，因為那裡的特徵值大。", 40: "殘差繼續下降，但剩下的誤差來自雜訊，多迭代不會改善。"}.get(j, ""), [1, 2] if j == 1 else [3, 4, 5, 6]))
steps("cg-steps", frames, """
    # CG(核 K = A*WA，右邊 b = A*Wy)
    x ← 0；r ← b；p ← r
    repeat
      q ← K p                          補零 FFT，一次 O(L^3 log L)
      a ← r'r / p'q；x ← x + a p；r_new ← r - a q
      p ← r_new + (r_new'r_new / r'r) p；r ← r_new
    until 殘差夠小或達到次數上限
    return x
    """)
