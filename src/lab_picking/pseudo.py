"""偽標籤的信心門檻：學生模型的分界點偏多少，理論與模擬。"""
import numpy as np
from scipy.stats import norm
from _lab import plt, save, value, BLUE, ORANGE, GREEN, RED, GRAY

MU = 1.0                                                        # 兩類是 N(+1,1) 與 N(-1,1)，各占一半


def upper_mean(c):
    """x 來自兩類各半的混合，E[x | x > c] 與 P(x > c)。"""
    P = .5 * (norm.cdf(MU - c) + norm.cdf(-MU - c))
    E = .5 * (MU * norm.cdf(MU - c) + norm.pdf(c - MU) - MU * norm.cdf(-MU - c) + norm.pdf(c + MU))
    return E / P, P


def student(b, delta):
    """教師模型的分界點 b，只留 |x-b| > delta；回傳學生模型的分界點、保留比例、錯標比例。"""
    mp, Pp = upper_mean(b + delta)
    mm, Pm = upper_mean(-b + delta)                             # 對稱：E[x|x<c] = -E[x|x>-c]
    wrong = .5 * (norm.cdf(-MU - b - delta) + norm.cdf(-MU + b - delta))
    return (mp - mm) / 2, Pp + Pm, wrong / (Pp + Pm)


tau = np.array([.5, .6, .7, .8, .9, .95, .99])
delta = np.log(tau / (1 - tau)) / (2 * MU)                      # 信心值 tau 對應的距離
b0 = 0.6
rng = np.random.default_rng(0)
print("教師模型的分界點 0.6（真值 0）")
print("門檻   學生模型的分界點（理論）（模擬）  保留比例  錯標比例")
sim = []
for t, d in zip(tau, delta):
    y = rng.choice([-1, 1], 200000); x = y * MU + rng.normal(size=y.size)
    k, lab = abs(x - b0) > d, np.where(x > b0, 1, -1)
    sim.append(.5 * (x[k & (lab == 1)].mean() + x[k & (lab == -1)].mean()))
    b, keep, w = student(b0, d)
    print(f"{t:.2f}   {b:8.3f} {sim[-1]:10.3f} {keep:12.2f} {w:10.3f}")

# 小樣本：教師模型由每類 m 筆標註估計，未標註資料 N 筆
m, N, REP = 5, 400, 4000
err = lambda b: .5 * (norm.cdf(-MU - b) + norm.cdf(-MU + b))
res = np.zeros((len(tau) + 1, REP)); only = np.zeros((len(tau), REP))
for r in range(REP):
    lp, ln = MU + rng.normal(size=m), -MU + rng.normal(size=m)
    b = (lp.mean() + ln.mean()) / 2
    x = rng.choice([-1, 1], N) * MU + rng.normal(size=N)
    res[0, r] = b
    for j, d in enumerate(delta):
        u, v = x[x > b + d], x[x < b - d]
        if u.size and v.size:
            only[j, r] = (u.mean() + v.mean()) / 2
        res[j + 1, r] = ((lp.sum() + u.sum()) / (m + u.size) + (ln.sum() + v.sum()) / (m + v.size)) / 2
ro = np.sqrt((only ** 2).mean(1))
rms, ex = np.sqrt((res ** 2).mean(1)), (err(res) - err(0)).mean(1)
print("\n每類 5 筆標註、400 筆未標註：分界點的均方根誤差")
print(f"只用標註 {rms[0]:.3f}\n門檻   只用偽標籤  標註＋偽標籤")
for t, a, b in zip(tau, ro, rms[1:]):
    print(f"{t:.2f} {a:10.3f} {b:12.3f}")
# 反覆自訓練
path = {}
for t in (.5, .9):
    d = np.log(t / (1 - t)) / 2; b = b0; path[t] = [b]
    for _ in range(8):
        b = student(b, d)[0]; path[t].append(b)
S = [student(b0, d) for d in delta]
value(b5=S[0][0], b9=S[4][0], b99=S[6][0], k5=S[0][1], k9=S[4][1], k99=S[6][1], w5=S[0][2], w9=S[4][2], w99=S[6][2],
      gap=max(abs(np.array(sim) - [s[0] for s in S])), rms0=rms[0], rms5=rms[1], rms9=rms[5], rms99=rms[7], ex0=ex[0], ex5=ex[1], ex9=ex[5],
      ro5=ro[0], ro9=ro[4], ro99=ro[6], it5=path[.5][8], it9=path[.9][8])

# hide
fig, ax = plt.subplots(1, 3, figsize=(12.6, 3.6))
g = np.linspace(.5, .995, 100); dd = np.log(g / (1 - g)) / 2; T = np.array([student(b0, d) for d in dd])
ax[0].plot(g, T[:, 1], color=BLUE, label="保留比例"), ax[0].plot(g, T[:, 2], color=RED, label="錯標比例")
ax[0].set(xlabel="信心門檻 $\\tau$", title="門檻越高，留得越少也越準"); ax[0].legend()
ax[1].plot(g, T[:, 0], color=BLUE, label="理論"), ax[1].plot(tau, sim, "o", color=ORANGE, label="模擬")
ax[1].axhline(b0, color=GRAY, ls="--", label="教師模型"), ax[1].axhline(0, color=GREEN, lw=1.2, label="最佳分界")
ax[1].set(xlabel="信心門檻 $\\tau$", ylabel="學生模型的分界點", title="未標註資料無限多"); ax[1].legend(fontsize=9)
ax[2].plot(tau, rms[1:], "o-", label="標註＋偽標籤"), ax[2].plot(tau, ro, "s-", label="只用偽標籤"), ax[2].axhline(rms[0], color=GRAY, ls="--", label="只用標註")
ax[2].set(xlabel="信心門檻 $\\tau$", ylabel="分界點的均方根誤差", title="每類 5 筆標註", ylim=(0, None)); ax[2].legend(fontsize=9)
save(fig, "pseudo")
