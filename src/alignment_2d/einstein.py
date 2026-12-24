"""純雜訊對齊到參考之後，平均會長得像參考。"""
import numpy as np
from _al import PART, align, shift_grid, undo
from _lab import plt, save, show, value, BLUE, ORANGE
from _spa import project, random_rotations

rng = np.random.default_rng(8); L = 48; S = shift_grid(4)
a = project(random_rotations(1, np.random.default_rng(3)), L, **PART)[0]
ns = [1, 30, 300, 3000]; Y = rng.normal(size=(ns[-1], L, L))              # 只有雜訊，σ = 1
psi, t, score = align(Y, a, S, nth=120)
Z = undo(Y, psi, t)
g = np.hypot(*np.meshgrid(np.arange(L) - L // 2, np.arange(L) - L // 2)) <= 18
cc = lambda u: np.corrcoef(u[g], a[g])[0, 1]
# hide
rnd = undo(Y, rng.uniform(0, 2 * np.pi, len(Y)), S[rng.integers(0, len(S), len(Y))]).mean(0)
fig, ax = plt.subplots(1, 6, figsize=(12.4, 2.4))
show(ax[0], a, "參考影像")
for x, n in zip(ax[1:], ns): show(x, Z[:n].mean(0), f"{n:,} 張，相關 {cc(Z[:n].mean(0)):.2f}")
show(ax[5], rnd, f"不對齊，相關 {cc(rnd):.2f}")
save(fig, "einstein")
m = np.mean(score) / np.linalg.norm(a)
print(f"最大相關的平均（以 σ‖a‖ 為單位）{m:.2f}；候選 {len(S)*120:,} 個，√(2 ln M) = {np.sqrt(2*np.log(len(S)*120)):.2f}")
print(f"3,000 張純雜訊平均後與參考的相關 {cc(Z.mean(0)):.2f}；隨機擺放再平均 {cc(rnd):.2f}")
value(cc=cc(Z.mean(0)), cr=cc(rnd), m=m, M=len(S) * 120, ub=np.sqrt(2 * np.log(len(S) * 120)))
