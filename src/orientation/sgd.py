"""隨機梯度下降的初始模型，對照從同一個起點出發的整批 EM。"""
import numpy as np
from _spa import random_rotations, volume
from _ops import apply, cg, images, molecule, shell_filter, so3_grid
from _ab import Data, accumulate, fsc_aligned, score, weights
from _lab import plt, show, save, steps, value, BLUE, ORANGE, GRAY

rng = np.random.default_rng(10)
L, n, kmax = 32, 1200, 8; mol = molecule(); V = volume(L, *mol); R = random_rotations(n, rng); X = images(R, L, mol)
sigma = np.sqrt(X.var() / 0.2); data = Data(X + rng.normal(scale=sigma, size=X.shape), sigma, kmax, 48)
G = so3_grid(2, 48); shell = np.maximum(np.arange(kmax + 1), 0.5)        # 48 個方向（約 29°），平面內 48 格
band = lambda U: shell_filter(U, np.ones(kmax + 1))
lam = 0.02 * n * L / (2 * shell)                                         # 弱的正則化

def start(rng):
    """10 張影像給隨機角度，重建出一團沒有結構的東西。"""
    w = np.zeros((10, G.shape[0], 48)); w[np.arange(10), rng.integers(G.shape[0], size=10), rng.integers(48, size=10)] = 1
    b, _ = accumulate(w, data, rng.integers(n, size=10), G)
    return shell_filter(b, 2 * shell / (10 * L))

def sgd(U, rng, iters=160, batch=60, mu=0.9, eta=0.4, trace=None):
    d = np.zeros_like(U)
    for t in range(iters):
        i = rng.choice(n, batch, replace=False)
        km = int(np.clip(3 + (kmax - 3) * t / (0.5 * iters), 3, kmax))   # 頻率逐步放寬
        w = weights(U, data, i, G, km)                                   # 只對 mini-batch 做 E 步
        g = n / batch * accumulate(w, data, i, G, U) - shell_filter(U, lam)   # 對數後驗的梯度
        d = mu * d + (1 - mu) * eta * shell_filter(g, 1 / (n * L / (2 * shell) + lam))
        U = U + d
        if trace is not None: trace.append(U)
    return U

def em(U, iters=12, trace=None):
    everyone = np.arange(n)
    for t in range(iters):
        km = int(np.clip(3 + (kmax - 3) * t / (0.5 * iters), 3, kmax))   # 和 SGD 相同的頻率放寬
        b, K = accumulate(weights(U, data, everyone, G, km), data, everyone, G)
        U = cg(lambda x: band(apply(K, x)) + shell_filter(x, lam), band(b), 12)
        if trace is not None: trace.append(U)
    return U

# hide
ev = np.arange(150); Rt = R[ev]
def judge(U): e, fl, Q = score(U, data, ev, G, Rt); return fsc_aligned(U, V, Q, fl, kmax), e
res = {"SGD": [], "整批 EM": []}; runs = []; ns = 5
for s in range(ns):
    r = np.random.default_rng(100 + s); U0 = start(r); ta, tb = [], []; a = sgd(U0, r, trace=ta); b = em(U0, trace=tb); runs.append((U0, ta, tb))
    for k, U in (("SGD", a), ("整批 EM", b)): res[k].append(judge(U))
for k, v in res.items(): print(f"{k:<6s}　第 5 殼 FSC", [round(float(f[4]), 2) for f, _ in v], "　角度誤差（度）", [round(float(e)) for _, e in v])
ok = {k: sum(f[4] > .7 for f, _ in v) for k, v in res.items()}; print("成功（第 5 殼 FSC > 0.7）的次數", ok)
best = int(np.argmax([f[4] for f, _ in res["SGD"]])); U0, ta, tb = runs[best]
value(n=ns, sgd=ok["SGD"], em=ok["整批 EM"], pas=160 * 60 / n, epass=12)
fig, ax = plt.subplots(2, ns + 1, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1] * ns + [1.7]})
for row, (k, j, c) in enumerate((("SGD", 1, BLUE), ("整批 EM", 2, ORANGE))):
    for s in range(ns): show(ax[row, s], runs[s][j][-1].sum(0), f"起點 {s + 1}：FSC {res[k][s][0][4]:.2f}")
    ax[row, 0].set_ylabel(k)
    for f, _ in res[k]: ax[row, -1].plot(range(1, kmax + 1), f, color=c, alpha=.6)
    ax[row, -1].set_ylim(-.3, 1.05); ax[row, -1].set_title("和真值的 FSC"); ax[row, -1].set_xlabel("頻率殼層")
save(fig, "sgd"); frames = []
for t in (0, 10, 20, 40, 60, 90, 120, 160):
    U = U0 if t == 0 else ta[t - 1]; w = weights(U, data, ev, G, int(np.clip(3 + 5 * t / 80, 3, 8))); neff = np.median(1 / np.sum(w ** 2, (1, 2))); f, e = judge(U)
    fig, a = plt.subplots(1, 4, figsize=(10.8, 2.8), gridspec_kw={"width_ratios": [1, 1, 1.4, 1.3]})
    show(a[0], U.sum(0), f"第 {t} 步：沿 z 的投影"); show(a[1], U[16], "中央切面"); h = w[0].max(1); a[2].bar(range(len(h)), h / h.max(), color=BLUE); a[2].set_title("第 1 張影像：各方向的權重"); a[2].set_xlabel("方向編號"); a[2].set_yticks([])
    a[3].plot(range(1, kmax + 1), f, color=ORANGE); a[3].set_ylim(-.3, 1.05); a[3].set_title("和真值的 FSC"); a[3].set_xlabel("頻率殼層")
    frames.append((fig, f"第 {t} 步，已讀過 {t * 60:,} 張次影像。每張影像的有效角度數中位數 {neff:.1f}，角度誤差中位數 {e:.0f}°。" + {0: "起點由 10 張給了隨機角度的影像重建而來。", 160: "最後的角度誤差受格點間隔限制，接下來交給精修。"}.get(t, ""), [1] if t == 0 else [2, 3, 4, 5]))
steps("sgd-steps", frames, """
    # SGD(影像 y[1..n]，隨機起點 V，學習率 η，動量 μ)
    V ← 用幾張隨機角度的影像重建；d ← 0
    for t = 1..T
      抽一個 mini-batch B，允許的最高頻率隨 t 放寬
      對 B 的每張影像算所有角度的後驗權重 w
      g ← (n/|B|) Σ_B Σ_φ w A*(y − A V) − Λ V
      d ← μ d + (1−μ) η C⁻¹ g；V ← V + d       C 是每殼的資料精度
    return V
    """)
