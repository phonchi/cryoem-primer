"""截斷與收縮：同一組奇異值，兩種用法。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY

rng = np.random.default_rng(2)
n, p, r = 800, 400, 5
b = p / n
theta = np.array([3.0, 2.2, 1.6, 1.1, 0.95])           # 訊號奇異值（以 √n σ 為單位）
U, _ = np.linalg.qr(rng.normal(size=(n, r))); V, _ = np.linalg.qr(rng.normal(size=(p, r)))
S = U * theta @ V.T
eta = lambda y: np.where(y > 1 + np.sqrt(b), np.sqrt(np.maximum((y ** 2 - b - 1) ** 2 - 4 * b, 0)) / np.maximum(y, 1e-9), 0)
err = {k: [] for k in ("hard", "shrink", "oracle")}
for _ in range(20):
    Y = S + rng.normal(size=(n, p)) / np.sqrt(n)
    A, s, Bt = np.linalg.svd(Y, full_matrices=False)
    f = lambda w: np.sum((A * w @ Bt - S) ** 2)
    err["hard"].append([f(np.where(np.arange(p) < k, s, 0)) for k in range(0, 13)])
    err["shrink"].append(f(eta(s)))
    err["oracle"].append(f(np.einsum("ij,ij->j", A, S @ Bt.T)))     # 用真值決定最好的權重
h = np.mean(err["hard"], 0); sh, orc = np.mean(err["shrink"]), np.mean(err["oracle"])
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.3))
y = np.linspace(0, 3.6, 400)
ax[0].plot(y, np.where(y > 1 + np.sqrt(b), y, 0), color=ORANGE, label="截斷：留下的原樣保留")
ax[0].plot(y, eta(y), color=BLUE, label="最佳收縮（Frobenius 損失）")
ax[0].axvline(1 + np.sqrt(b), color=GRAY, ls=":"); ax[0].set_xlabel("觀測奇異值"); ax[0].set_ylabel("使用的奇異值"); ax[0].set_ylim(-.1, 4.6); ax[0].legend(fontsize=9, loc="upper left")
ax[1].plot(range(13), h, "o-", color=ORANGE, label="截斷到秩 k")
ax[1].axhline(sh, color=BLUE, label="收縮"); ax[1].axhline(orc, color=GREEN, ls="--", label="已知真值的最佳權重")
ax[1].set_xlabel("保留的秩 k"); ax[1].set_ylabel("平方誤差"); ax[1].legend(fontsize=9)
save(fig, "shrink")
print("截斷各秩的誤差：", np.round(h[:9], 2)); print(f"收縮 {sh:.2f}　真值權重 {orc:.2f}")
value(best=int(np.argmin(h)), hbest=h.min(), hr=h[r], sh=sh, orc=orc, gain=100 * (1 - sh / h.min()))
