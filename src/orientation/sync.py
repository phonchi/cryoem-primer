"""旋轉同步化：多數相對旋轉是錯的，仍可由前三個特徵向量求出全部角度。"""
import numpy as np
from _spa import random_rotations
from _ops import register
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY, RED

rng = np.random.default_rng(4)

def measure(R, p):
    """相對旋轉 RᵢRⱼᵀ；每一對以機率 p 正確，否則換成均勻的隨機旋轉。"""
    n = len(R); S = np.zeros((3 * n, 3 * n)); bad = random_rotations(n * n, rng).reshape(n, n, 3, 3); ok = rng.random((n, n)) < p
    for i in range(n):
        for j in range(i + 1, n):
            S[3 * i:3 * i + 3, 3 * j:3 * j + 3] = R[i] @ R[j].T if ok[i, j] else bad[i, j]
    return S + S.T

def synchronize(S):
    """取最大的三個特徵向量，每個 3×3 區塊投影到最近的旋轉。"""
    n = len(S) // 3; w, U = np.linalg.eigh(S); B = U[:, -3:].reshape(n, 3, 3)
    if np.mean(np.linalg.det(B)) < 0: B = B @ np.diag([1, 1, -1])         # 特徵向量的正負號不定
    u, _, v = np.linalg.svd(B)
    d = np.linalg.det(u @ v); u[:, :, 2] *= d[:, None]
    return u @ v, w

# hide
fig, ax = plt.subplots(1, 3, figsize=(11.2, 3.2)); n = 150; R = random_rotations(n, rng); edge = lambda p: 2 * np.sqrt(n * (1 - p * p))
for a, p in zip(ax, (.03, .2)):
    w = synchronize(measure(R, p))[1]; a.hist(w, 60, color=GRAY); a.axvline(edge(p), color=RED, ls="--", label="雜訊邊緣"); a.set_title(f"正確率 p = {p}"); a.set_xlabel("特徵值"); a.set_yscale("log"); [a.axvline(v, ymax=.35, color=BLUE, lw=2) for v in w[-3:]]; a.legend(fontsize=9)
    value(**{f"top{str(p)[2:]}": w[-1], f"pred{str(p)[2:]}": n * p + (1 - p * p) / p, f"edge{str(p)[2:]}": edge(p)})
out = {}
for m, c in ((50, GREEN), (150, BLUE)):
    ps = np.array([.02, .04, .06, .08, .1, .15, .2, .3, .5]); e = []
    for p in ps: Rm = random_rotations(m, rng); e.append(np.mean([register(synchronize(measure(Rm, p))[0], Rm)[1] for _ in range(2)]))
    ax[2].semilogx(ps, e, "o-", color=c, label=f"n = {m}"); ax[2].axvline(1 / np.sqrt(m), color=c, ls=":"); out[m] = dict(zip(ps.tolist(), e))
ax[2].set_xlabel("正確率 p"); ax[2].set_ylabel("角度誤差中位數（度）"); ax[2].legend(fontsize=9)
ax[2].set_xticks([.02, .05, .1, .2, .5], ["0.02", "0.05", "0.1", "0.2", "0.5"]); ax[2].minorticks_off()
save(fig, "sync")
for m, d in out.items(): print(f"n = {m}　門檻 {1 / np.sqrt(m):.3f}　", {k: round(float(v), 1) for k, v in d.items()})
value(t50=1 / np.sqrt(50), t150=1 / np.sqrt(150), e10=out[150][.1], e20=out[150][.2], e02=out[150][.02])
