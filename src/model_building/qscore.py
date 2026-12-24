"""Q-score：原子周圍的徑向剖面和參考高斯的相關。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, RED, GRAY
from _mol import chain, atoms

def qscore(value_at, x, a, mean, std, n_pts=8, sigma=0.6, rng=None):
    """x：所有原子；a：要評分的原子編號；value_at(p)：在任意點 p 內插密度。"""
    rng = rng or np.random.default_rng(0); u, v = [value_at(x[a][None])[0]] * n_pts, [mean + 10 * std] * n_pts; A, B = mean + 10 * std, mean - std
    for r in np.arange(0.1, 2.01, 0.1):
        d = rng.normal(size=(200, 3)); p = x[a] + r * d / np.linalg.norm(d, axis=1, keepdims=True)
        own = np.linalg.norm(p[:, None] - x[None], axis=2).argmin(1) == a   # 只留離這顆原子最近的點
        p = p[own][:n_pts]
        if len(p): u.extend(value_at(p)); v.extend([(A - B) * np.exp(-r ** 2 / (2 * sigma ** 2)) + B] * len(p))
    u, v = np.array(u) - np.mean(u), np.array(v) - np.mean(v)
    return u @ v / np.sqrt((u @ u) * (v @ v))

# hide
rng = np.random.default_rng(2); x = atoms(chain(40, rng), rng, per=5); pick = rng.choice(len(x), 30, replace=False)
def field(y, sg): return lambda p: np.exp(-((p[:, None] - y[None]) ** 2).sum(2) / (2 * sg ** 2)).sum(1) / sg ** 3
def stats(f): p = rng.uniform(-22, 22, (4000, 3)); v = f(p); return v.mean(), v.std()
sgs = np.array([.4, .5, .6, .7, .85, 1.0, 1.25, 1.5, 2.0]); errs = np.array([0, .1, .2, .3, .5, .75, 1.0, 1.5]); Q = []; QE = []
for sg in sgs: f = field(x, sg); m = stats(f); Q.append([qscore(f, x, a, *m, rng=rng) for a in pick])
f = field(x, .6); m = stats(f); f2 = field(x, 1.0); m2 = stats(f2); QE2 = []
for e in errs:
    y = x + rng.normal(size=x.shape) * e / np.sqrt(3); QE.append([qscore(f, y, a, *m, rng=rng) for a in pick]); QE2.append([qscore(f2, y, a, *m2, rng=rng) for a in pick])
sc = qscore(lambda p: 5 * f(p) + 3, x, pick[0], *m, rng=np.random.default_rng(1)) - qscore(f, x, pick[0], *m, rng=np.random.default_rng(1))
Q, QE, QE2 = map(np.array, (Q, QE, QE2)); r = np.linspace(0, 2, 60); fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
for sg, c in ((.4, GREEN), (.6, BLUE), (1.0, ORANGE), (2.0, RED)): ax[0].plot(r, np.exp(-r ** 2 / (2 * sg ** 2)), color=c, label=f"$\\sigma$ = {sg} Å" + ("（參考）" if sg == .6 else ""))
ax[0].set_xlabel("到原子中心的距離（Å）"); ax[0].set_title("單一原子的剖面"); ax[0].legend(fontsize=9); ax[1].errorbar(sgs, Q.mean(1), Q.std(1), fmt="o-", color=BLUE, capsize=2); ax[1].axvline(.6, color=GRAY, ls=":"); ax[1].set_xlabel("密度中原子的寬度 σ（Å）"); ax[1].set_title("座標正確時的 Q"); ax[2].errorbar(errs, QE.mean(1), QE.std(1), fmt="o-", color=BLUE, capsize=2, label="σ = 0.6 Å"); ax[2].errorbar(errs + .02, QE2.mean(1), QE2.std(1), fmt="o-", color=ORANGE, capsize=2, label="σ = 1.0 Å"); ax[2].set_xlabel("座標的均方根誤差（Å）"); ax[2].set_title("座標有誤差時的 Q"); ax[2].legend(fontsize=9)
save(fig, "qscore")
print("寬度 σ ", *[f"{s:5.2f}" for s in sgs]); print("平均 Q ", *[f"{q:5.2f}" for q in Q.mean(1)]); print("標準差 ", *[f"{q:5.2f}" for q in Q.std(1)]); print("座標誤差", *[f"{s:5.2f}" for s in errs]); print("Q，0.6 Å", *[f"{q:5.2f}" for q in QE.mean(1)]); print("Q，1.0 Å", *[f"{q:5.2f}" for q in QE2.mean(1)]); print(f"密度乘 5 再加 3，Q 的改變 {sc:.1e}")
value(q6=Q.mean(1)[2], q4=Q.mean(1)[0], q10=Q.mean(1)[5], q20=Q.mean(1)[8], sd10=Q.std(1)[5], e5=QE.mean(1)[4], e10=QE.mean(1)[6], f0=QE2.mean(1)[0], f5=QE2.mean(1)[4], f3=QE2.mean(1)[3], esd=QE.std(1)[4])
