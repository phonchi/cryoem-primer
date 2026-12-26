"""逐粒子軌跡：高斯過程先驗下的最大後驗估計。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY, PURPLE

def gp_map(obs, prec, pos, sv, sd, sa):
    """obs: (P,F) 每個影格量到的位置；prec: 每次量測的精度 1/σ²。x、y 兩個方向分開呼叫。
    v[p,f] = s[p,f+1]-s[p,f]，先驗 v[:,f] ~ N(0, sv² exp(-距離/sd))，相鄰影格的 v 差距 ~ N(0, sa²)。"""
    P, F = obs.shape
    dist = np.linalg.norm(pos[:, None] - pos[None], axis=2)
    lam, W = np.linalg.eigh(sv ** 2 * np.exp(-dist / sd))
    B = W * np.sqrt(np.clip(lam, 1e-9, None))            # v[:,f] = B c[f]，先驗變成 c ~ N(0, I)
    C = np.tril(np.ones((F, F - 1)), -1)                 # 位置 = 起點 + 速度的累加
    M = np.concatenate([np.kron(np.eye(P), np.ones((F, 1))), np.kron(B, C)], 1)       # s = M [起點; c]
    D = np.diff(np.eye(F - 1), axis=0)                   # 速度的時間差分
    Q = np.zeros((P * F,) * 2)
    Q[P:, P:] = np.eye(P * (F - 1)) + np.kron(np.diag(lam.clip(1e-9)), D.T @ D) / sa ** 2
    H = prec * M.T @ M + Q
    return (M @ np.linalg.solve(H, prec * M.T @ obs.ravel())).reshape(P, F)

# hide
rng = np.random.default_rng(21)
P, F, Lx = 40, 16, 3600.0                                # 粒子數、影格數、視野邊長（Å）
pos = rng.uniform(0, Lx, (P, 2))
u, v = (pos / Lx - .5).T; t = np.arange(F); g = 1 - np.exp(-t / 4.0)
D0 = np.linalg.norm(pos[:, None] - pos[None], axis=2); chol = np.linalg.cholesky(0.12 ** 2 * np.exp(-(D0 / 900) ** 2) + 1e-8 * np.eye(P))
def smooth_field():                                      # 平滑的隨機成分：空間相關、時間上緩慢變化
    a = chol @ rng.normal(size=(P, F - 1)); a = np.stack([a[:, max(0, i - 2):i + 1].mean(1) for i in range(F - 1)], 1) * 1.7
    return np.c_[np.zeros(P), np.cumsum(a, 1)]
truth = np.stack([(6 + 7 * u * (1 - v))[:, None] * g + smooth_field(), (-3 + 6 * v + 4 * u ** 2)[:, None] * g + smooth_field()], -1)
c0 = lambda s: s - s.mean(1, keepdims=True)              # 每顆粒子的絕對位置不影響成像，先扣掉
rmse = lambda e: np.sqrt(np.mean(np.sum((c0(e) - c0(truth)) ** 2, -1)))
def poly(obs):
    S = np.stack([np.ones(P), u, u * u, v, v * v, u * v], 1); q = np.stack([t / F, (t / F) ** 2, (t / F) ** 3], 1)
    X = np.c_[np.kron(np.eye(P), np.ones((F, 1))), np.kron(S, q)]                     # 各粒子起點 + 18 項
    return np.stack([(X @ np.linalg.lstsq(X, obs[..., k].ravel(), rcond=None)[0]).reshape(P, F) for k in (0, 1)], -1)
sig = np.array([0.5, 1, 2, 4, 8.0]); names = ["各粒子獨立", "整體平移", "18 項多項式", "高斯過程 MAP"]; R = np.zeros((len(sig), 4))
for i, s in enumerate(sig):
    for r in range(8):
        obs = truth + rng.normal(scale=s, size=truth.shape)
        gp = np.stack([gp_map(obs[..., k], 1 / s ** 2, pos, 0.6, 2500.0, 0.25) for k in (0, 1)], -1)
        glob = np.broadcast_to(c0(obs).mean(0), truth.shape)
        R[i] += [rmse(e) / 8 for e in (obs, glob, poly(obs), gp)]
        if s == 2 and r == 0: ex = (obs, poly(obs), gp)
print("量測誤差 σ（Å）", *[f"{n:>10s}" for n in names])
for s, a in zip(sig, R): print(f"{s:12.1f}  ", *[f"{x:12.2f}" for x in a])
fig, ax = plt.subplots(1, 3, figsize=(11, 3.5), width_ratios=[1, 1, 1.15])
for a, e, ti in [(ax[0], ex[0], "量到的位置，$\\sigma$ = 2 Å"), (ax[1], ex[2], "高斯過程 MAP")]:
    for p in range(P):
        z = pos[p] + 45 * (c0(e)[p] - c0(e)[p, 0] * 0); w = pos[p] + 45 * c0(truth)[p]
        a.plot(*z.T, color=BLUE, lw=.9); a.plot(*w.T, color=ORANGE, lw=1.3)
    a.set_title(ti); a.set_xticks([]); a.set_yticks([]); a.set_aspect("equal")
ax[0].plot([], [], color=ORANGE, label="真值"); ax[0].plot([], [], color=BLUE, label="估計"); fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower left", ncols=2, fontsize=9)
for k, (n, c) in enumerate(zip(names, [GRAY, GREEN, ORANGE, BLUE])): ax[2].loglog(sig, R[:, k], "o-", color=c, label=n)
ax[2].set_xticks(sig, [f"{s:g}" for s in sig]); ax[2].set_yticks([.2, .5, 1, 2, 5, 10], ["0.2", "0.5", "1", "2", "5", "10"]); ax[2].minorticks_off(); ax[2].set_xlabel("每個影格的量測誤差（Å）"); ax[2].set_title("軌跡誤差（Å）"); ax[2].legend(fontsize=8.5)
save(fig, "local")
value(**{f"{n}{int(10*s)}": R[i, k] for i, s in enumerate(sig) for k, n in enumerate(["ind", "glo", "pol", "gp"])})
