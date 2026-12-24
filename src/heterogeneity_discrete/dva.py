"""帶投影的 PPCA：E 步解每張影像的座標，M 步解主成分。3DVA 是它的零雜訊極限。"""
import numpy as np
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, GRAY
from _spa import project, random_rotations

def dva(M, b, r, s2, iters=40, full=True, rng=None):
    """M:(n,m,m) 是 A_iᵀA_i，b:(n,m) 是 A_iᵀ(y_i − A_i μ)。full=False 時忽略事後共變異數（3DVA）。"""
    n, m = b.shape; W = rng.normal(size=(m, r)) * .1
    for _ in range(iters):
        MW = M @ W                                                       # A_iᵀA_i W
        G = np.einsum("ir,nis->nrs", W, MW) + (s2 if full else 1e-6) * np.eye(r)
        Gi = np.linalg.inv(G)
        z = np.einsum("nrs,ns->nr", Gi, b @ W)                           # E 步：事後平均
        C = np.einsum("nr,ns->nrs", z, z) + (s2 * Gi if full else 0)     # E 步：二階動差
        H = np.einsum("nrs,nij->risj", C, M, optimize=True).reshape(r * m, r * m)      # M 步：把 r 個主成分一起解
        W = np.linalg.solve(H + 1e-4 * np.trace(H) / (r * m) * np.eye(r * m), (z.T @ b).ravel()).reshape(r, m).T
        if not full: W = np.linalg.qr(W)[0]                              # 3DVA 每輪正交化
    return W, z

# hide
rng = np.random.default_rng(3); L, n = 16, 2000; g = np.arange(-7.2, 7.3, 2.4)
ctr = np.array([(u, v, w) for u in g for v in g for w in g if u * u + v * v + w * w <= 6.9 ** 2]); m = len(ctr); bw = 1.7
x = np.arange(L) - L // 2; Zg, Yg, Xg = np.meshgrid(x, x, x, indexing="ij")
ball = lambda c, w, a: a * np.exp(-((Xg - c[0]) ** 2 + (Yg - c[1]) ** 2 + (Zg - c[2]) ** 2) / (2 * w * w))
Phi = np.stack([ball(c, bw, 1.).ravel() for c in ctr], 1); Q, Rq = np.linalg.qr(Phi); T = np.linalg.inv(Rq)       # 正交化的平滑基底
def centers(t):
    c = np.zeros((len(t), 4, 3)); c[:, 1] = (-4., 1., 1.); c[:, 2] = np.stack([4.6 * np.cos(t), 4.6 * np.sin(t), 0 * t], 1); c[:, 3] = (-.5, -3.5, -3.5); return c
wd = np.array([2.6, 1.9, 1.9, 1.8]); amp = np.array([1., 1., 1.2, .9])
t = rng.uniform(-.6, .6, n); o = rng.random(n) < .5; R = random_rotations(n, rng); c = centers(t)
X = project(R, L, None, c[:, :3], wd[:3], amp[:3]) + o[:, None, None] * project(R, L, None, c[:, 3:], wd[3:], amp[3:])
V = np.stack([sum(ball(c[i, j], wd[j], amp[j]) for j in range(4) if j < 3 or o[i]).ravel() for i in range(n)]).astype(np.float32)
sg = np.sqrt(np.var(X) / 1.0); Y = X + rng.normal(scale=sg, size=X.shape)
M = np.zeros((n, m, m), np.float32); PY = np.zeros((n, m))
for i in range(n):
    q = (R[i] @ ctr.T).T; gx = np.exp(-(x[None] - q[:, :1]) ** 2 / (2 * bw ** 2)); gy = np.exp(-(x[None] - q[:, 1:2]) ** 2 / (2 * bw ** 2))
    P = np.sqrt(2 * np.pi) * bw * (gy[:, :, None] * gx[:, None, :]).reshape(m, -1).T @ T; M[i] = P.T @ P; PY[i] = P.T @ Y[i].ravel()
def fit(k, r, **kw):
    H = M[:k].sum(0); mu = np.linalg.solve(H + 1e-4 * np.trace(H) / m * np.eye(m), PY[:k].sum(0)); W, z = dva(M[:k], PY[:k] - M[:k] @ mu, r, sg ** 2, **kw); return mu, W, z
Vm = V.mean(0); _, sv, Vt = np.linalg.svd(V[:1200] - Vm, full_matrices=False); U = Vt.T; ev = sv ** 2 / 1200
sub = lambda W, r: np.linalg.norm(np.linalg.qr(Q @ W)[0].T @ U[:, :r]) ** 2 / r
res = {}; print(f"影像 {n} 張 {L}×{L}，SNR 1，平滑基底 {m} 個係數")
for full, nm in ((True, "PPCA"), (False, "3DVA")):
    mu, W, z = fit(n, 3, full=full, iters=50, rng=np.random.default_rng(0)); u, s_, vt = np.linalg.svd((z - z.mean(0)) @ W.T, full_matrices=False)
    zt = u[:, :3] * s_[:3]; vol = Q @ vt[:3].T; res[nm] = (zt, vol); print(f"{nm}：前 3 維子空間與真值一致 {sub(W, 3):.3f}；座標標準差 {np.round(zt.std(0), 2)}（真值 {np.round(np.sqrt(ev[:3]), 2)}）")
    value(**{("s_full" if full else "s_dva"): sub(W, 3), ("sd_full" if full else "sd_dva"): zt[:, 0].std(), ("sd3_full" if full else "sd3_dva"): zt[:, 2].std()})
print("真共變異數前 6 個特徵值占比：", np.round(ev[:6] / ev.sum(), 3)); value(m=m, sdt=np.sqrt(ev[0]), sdt3=np.sqrt(ev[2]), ev2=ev[:2].sum() / ev.sum(), ev3=ev[:3].sum() / ev.sum())
zt, vol = res["PPCA"]; fig, ax = plt.subplots(2, 4, figsize=(10.5, 5), gridspec_kw={"width_ratios": [1, 1, 1, 1.6]}); mm = abs(U[:, :3].reshape(L, L, L, 3).sum(0)).max()
for j in range(3):
    sgn = np.sign(vol[:, j] @ U[:, j]); im = lambda v: v.reshape(L, L, L).sum(0)
    show(ax[0, j], im(U[:, j]), f"真主成分 {j+1}", cmap="RdBu_r", vmin=-mm, vmax=mm); show(ax[1, j], im(sgn * vol[:, j]), f"估計 {j+1}", cmap="RdBu_r", vmin=-mm, vmax=mm)
cc = lambda j, y: abs(np.corrcoef(y, zt[:, j])[0, 1]); jt = max(range(3), key=lambda j: cc(j, t)); jo = max(range(3), key=lambda j: cc(j, o))
ax[0, 3].scatter(np.degrees(t), zt[:, jt], c=np.where(o, ORANGE, BLUE), s=3); ax[0, 3].set_title(f"座標 {jt+1} 與臂的轉角（度）")
ax[1, 3].hist([zt[o, jo], zt[~o, jo]], 40, stacked=True, color=[ORANGE, BLUE], label=["有配體", "沒有"]); ax[1, 3].legend(fontsize=8); ax[1, 3].set_title(f"座標 {jo+1}"); ax[1, 3].set_yticks([])
save(fig, "dva"); value(ct=cc(jt, t), co=cc(jo, o), jt=jt + 1, jo=jo + 1); print(f"座標 {jt+1} 與轉角相關 {cc(jt, t):.3f}，座標 {jo+1} 與配體相關 {cc(jo, o):.3f}")

# 粒子數與秩
fig, ax = plt.subplots(figsize=(6.4, 3.4)); rs = [1, 2, 3, 4, 6]; print("每顆粒子的結構誤差（除以總變異），r =", rs)
for k, c_ in ((150, ORANGE), (600, GREEN), (2000, BLUE)):
    e = []
    for r in rs:
        mu, W, z = fit(k, r, iters=20, rng=np.random.default_rng(1)); e.append(np.mean(np.sum(((mu + z @ W.T) @ Q.T - V[:k]) ** 2, 1)) / ev.sum())
    ax.plot(rs, e, "o-", color=c_, label=f"n = {k}"); print(f"n={k}：", np.round(e, 3)); value(**{f"b{k}": rs[int(np.argmin(e))], f"e{k}": min(e), f"w{k}": e[-1]})
ax.axhline(1, color=GRAY, ls=":", lw=1.2); ax.set_xlabel("主成分個數 r"); ax.set_ylabel("相對誤差"); ax.legend(); save(fig, "rank_n")
