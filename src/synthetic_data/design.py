"""小型因子設計：訊噪比、影像數、姿態誤差對解析度的影響，以及配對比較與挑選偏差。"""
import itertools
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, RED, GRAY
from _ops import fsc, ft2, images, molecule, solve
from _pipe import rotvec
from _spa import random_rotations, volume

L = 24; mol = molecule(30, 1.0, 7.5); V = volume(L, *mol); SIG = images(random_rotations(200, np.random.default_rng(0)), L, mol).var()

def run(snr, n, err, seed, lam=1.0):
    """一次完整的小實驗；回傳對真值 FSC = 0.5 的殼層（越大越好）。亂數種子決定取向與雜訊。"""
    rng = np.random.default_rng(seed); R = random_rotations(n, rng); y = images(R, L, mol) / np.sqrt(SIG); y = y + rng.normal(size=y.shape) / np.sqrt(snr)
    E = rotvec(np.radians(err) * rng.normal(size=(n, 3))) @ R; c = fsc(solve(ft2(y), E, None, lam / snr * L * .02, iters=10), V)
    i = next((i for i in range(1, L // 2) if c[i] < .5), L // 2 - 1); return i - 1 + (c[i - 1] - .5) / (c[i - 1] - c[i])

levels = dict(訊噪比=(.03, .06), 影像數=(150, 300), 姿態誤差=(0., 6.)); reps = 10; X = np.array(list(itertools.product((-1, 1), repeat=3)))
y = np.array([[run(*(lv[(s + 1) // 2] for lv, s in zip(levels.values(), row)), seed=r) for r in range(reps)] for row in X])       # (8, 重複)
cols = {"訊噪比": X[:, 0], "影像數": X[:, 1], "姿態誤差": X[:, 2], "訊噪比×影像數": X[:, 0] * X[:, 1], "訊噪比×姿態": X[:, 0] * X[:, 2], "影像數×姿態": X[:, 1] * X[:, 2]}
eff = {k: (c @ y / 4) for k, c in cols.items()}                             # 每個重複（同一個種子）各算一次效應
# hide
A = np.array([run(.05, 200, 3., s) for s in range(40)]); B = np.array([run(.05, 200, 4., s) for s in range(40)]); B2 = np.array([run(.05, 200, 4., 500 + s) for s in range(40)])
sd_p, sd_i = (A - B).std(ddof=1), np.sqrt(A.var(ddof=1) + B2.var(ddof=1)); rng = np.random.default_rng(0); pool = np.concatenate([A, ]); Ms = np.array([1, 2, 5, 10, 20, 50]); best = [np.mean([rng.normal(size=M).max() for _ in range(4000)]) * A.std(ddof=1) for M in Ms]
fig, ax = plt.subplots(1, 3, figsize=(12, 3.5), gridspec_kw={"width_ratios": [1.4, 1, 1]}); m = [v.mean() for v in eff.values()]; se = [v.std(ddof=1) / np.sqrt(reps) for v in eff.values()]
ax[0].barh(range(6), m, xerr=2.26 * np.array(se), color=[BLUE] * 3 + [GRAY] * 3, capsize=3); ax[0].set_yticks(range(6)); ax[0].set_yticklabels(list(eff)); ax[0].invert_yaxis(); ax[0].axvline(0, color="k", lw=.8); ax[0].set_title("效應（殼層數，95% 區間）")
ax[1].plot(A, B, "o", color=BLUE, ms=4, label="相同種子"); ax[1].plot(A, B2, "x", color=GRAY, ms=5, label="不同種子"); l = [min(A.min(), B.min()), max(A.max(), B.max())]; ax[1].plot(l, l, "k:", lw=1); ax[1].set_xlabel("姿態誤差 3°"); ax[1].set_ylabel("姿態誤差 4°"); ax[1].set_title("到達的殼層"); ax[1].legend(fontsize=9)
ax[2].plot(Ms, best, "o-", color=RED, label="模擬"); ax[2].plot(Ms[1:], A.std(ddof=1) * np.sqrt(2 * np.log(Ms[1:])), "k:", label=r"$\tau\sqrt{2\ln M}$"); ax[2].set_xscale("log"); ax[2].set_xlabel("嘗試的設定數 $M$"); ax[2].set_title("只報最好一次的虛增"); ax[2].legend(fontsize=9)
save(fig, "design")
print("因子               效應    標準誤"); [print(f"{k:<10} {a:+.2f}   {b:.2f}") for k, a, b in zip(eff, m, se)]
print(f"3° 對 4°：平均差 {np.mean(A-B):.2f}；差的標準差 配對 {sd_p:.2f}，不配對 {sd_i:.2f}"); need = lambda s: int(np.ceil((2.8 * s / np.mean(A - B)) ** 2)); print(f"80% 檢定力所需重複：配對 {need(sd_p)}，不配對 {need(sd_i)}"); print(f"單次實驗的標準差 {A.std(ddof=1):.2f} 殼；20 種等價設定取最好，虛增 {best[4]:.2f} 殼")
value(e=m, se=se, dm=np.mean(A - B), sp=sd_p, si=sd_i, np=need(sd_p), ni=need(sd_i), sd=A.std(ddof=1), b20=best[4], reps=reps)
