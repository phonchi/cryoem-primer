"""類別與角度一起當潛在變數的 EM（二維物體、一維投影）。"""
import numpy as np
from _lab import plt, save, show, steps, value, BLUE, ORANGE, GREEN, RED, GRAY
from _toy import radon, blobs

def em(Y, P, logp, V, iters=30, lam=.05, pi=None, s2=None):
    """Y:(n,p) 影像；P:(A,p,p²) 各角度的投影矩陣；logp:(n,A) 每張影像的角度先驗；V:(K,p²) 初始結構。"""
    n, p = Y.shape; K = len(V)
    pi = np.full(K, 1 / K) if pi is None else pi; s2 = np.var(Y) if s2 is None else s2
    PtP = np.einsum("aqi,aqj->aij", P, P); y2 = np.sum(Y ** 2, 1); hist = []
    for _ in range(iters):
        M = np.einsum("aqi,ki->kaq", P, V)                              # 每個（類別, 角度）的投影
        d2 = y2[:, None, None] - 2 * np.einsum("nq,kaq->nka", Y, M) + np.sum(M ** 2, -1)
        g = np.log(pi)[:, None] + logp[:, None] - d2 / (2 * s2)         # E 步：log π_k p_i(φ) p(y|k,φ)
        m = g.max((1, 2), keepdims=True); w = np.exp(g - m); Z = w.sum((1, 2)); w /= Z[:, None, None]
        hist.append(np.sum(np.log(Z) + m[:, 0, 0]) - n * p / 2 * np.log(2 * np.pi * s2))
        N = w.sum(0); S = np.einsum("nka,nq->kaq", w, Y)                # 每格的有效張數與加權影像和
        for k in range(K):                                              # M 步：每一類解一次加權最小平方
            H = np.einsum("a,aij->ij", N[k], PtP); b = np.einsum("aqi,aq->i", P, S[k])
            V = V.copy(); V[k] = np.linalg.solve(H + lam * np.trace(H) / len(H) * np.eye(len(H)), b)
        pi = np.maximum(N.sum(1) / n, 1e-12)
        s2 = np.sum(w * d2) / (n * p)
    return V, pi, s2, w, np.array(hist)

# hide
from sklearn.metrics import adjusted_rand_score as ari
rng = np.random.default_rng(4)
p, A, n = 20, 60, 2000
ang = 2 * np.pi * np.arange(A) / A; P = radon(p, ang)
core = [(0, 0, 2.6, 1.), (-4, 2.5, 1.7, 1.1), (1.5, -5, 1.6, .9), (3, 1, 1.4, .8)]
T = np.stack([blobs(p, core + [(4.5, 5, 1.5, 1.1)]), blobs(p, core + [(-4.5, -4.5, 1.5, 1.1)])])
z = (rng.random(n) < .35).astype(int); a = rng.integers(0, A, n)
X = np.einsum("nqi,ni->nq", P[a], T[z]); sig = np.sqrt(np.var(X) / 2.0); Y = X + rng.normal(scale=sig, size=X.shape)
ref = ang[a] + rng.normal(scale=np.radians(6), size=n)                   # 共識精修給的角度，誤差約 6°
dev = np.angle(np.exp(1j * (ang[None] - ref[:, None]))); logp = -dev ** 2 / (2 * np.radians(6) ** 2); logp -= np.log(np.exp(logp).sum(1, keepdims=True))
Vc, _, s2c, _, _ = em(Y, P, logp, np.zeros((1, p * p)), 12)                   # 共識圖：K = 1
acc = lambda w: max(np.mean(w.sum(2).argmax(1) == z), np.mean(w.sum(2).argmax(1) != z))

def seeds(K, r):
    """每個起始結構：共識圖加上低頻的隨機擾動。"""
    e = r.normal(size=(K, p, p)); f = np.fft.fft2(e); q = np.hypot(np.fft.fftfreq(p)[:, None], np.fft.fftfreq(p)[None])
    e = np.real(np.fft.ifft2(f * np.exp(-(q / .12) ** 2))).reshape(K, -1)
    return Vc + e * (.15 * Vc.std() / e.std())

# 逐步動畫
V0 = seeds(2, np.random.default_rng(1)); frames = []; V, pi, s2 = V0, None, s2c
cks = [0, 1, 3, 6, 10, 20, 40]; done = 0; h = []; w = None
rad = np.hypot(*np.meshgrid(np.arange(p) - 9.5, np.arange(p) - 9.5)) < 9.5
for t in cks:
    if t > done:
        V, pi, s2, w, hh = em(Y, P, logp, V, t - done, pi=pi, s2=s2); h += list(hh); done = t
    fig, ax = plt.subplots(1, 4, figsize=(9.4, 2.7))
    for k in range(2): show(ax[k], np.where(rad, V[k].reshape(p, p), 0), f"結構 {k+1}" + (f"（{pi[k]:.0%}）" if pi is not None else ""), vmin=0, vmax=1.6)
    D = np.where(rad, (V[0] - V[1]).reshape(p, p), 0); show(ax[2], D, "結構 1 − 結構 2", cmap="RdBu_r", vmin=-1.1, vmax=1.1)
    if w is not None:
        q = w.sum(2)[:, 0]; b = np.linspace(0, 1, 21)
        ax[3].hist([q[z == 0], q[z == 1]], b, stacked=True, color=[BLUE, ORANGE], label=["真類別 A", "真類別 B"]); ax[3].legend(fontsize=8)
    ax[3].set_title("屬於結構 1 的後驗機率"); ax[3].set_xlim(0, 1); ax[3].set_yticks([])
    txt = "起點：兩個結構都是共識圖加上小的低頻擾動，差異圖沒有意義。" if t == 0 else \
          f"第 {t} 輪之後。指派正確率 {acc(w):.1%}，平均最大類別機率 {w.sum(2).max(1).mean():.2f}。" + \
          {1: "差異還很小，幾乎每張影像屬於兩類的機率都接近一半。", 3: "差異圖開始往兩個位置集中。"}.get(t, "")
    frames.append((fig, txt, [1] if t == 0 else [3, 4, 5, 6, 7]))
steps("em-steps", frames, """
    V[1..K] ← 共識圖 + 隨機低頻擾動;  π ← 1/K
    repeat
      for 每張影像 i、類別 k、角度 φ:
        w[i,k,φ] ∝ π_k · p_i(φ) · exp(-|y_i - A_φ V_k|² / 2σ²)
      每張影像的 w 正規化為總和 1
      V_k ← 用權重 w[:,k,:] 做一次重建;  π_k ← 平均 w
      σ² ← 加權殘差平方的平均
    until 概似不再上升
    """)
print(f"K=2 收斂：比例 {np.round(np.sort(pi), 3)}（真值 0.35／0.65 附近），正確率 {acc(w):.3f}，σ²/真值 = {s2/sig**2:.3f}")
_, _, _, ws, _ = em(Y, P, logp, np.stack([Vc, Vc]).reshape(2, -1), 40)
same = float(np.abs(ws.sum(2) - .5).max())
# 已知角度與真結構時的上限
M = np.einsum("nqi,ki->nkq", P[a], T); d = np.sum((Y[:, None] - M) ** 2, -1); o = np.mean(((d[:, 0] - d[:, 1]) / (2 * sig ** 2) + np.log(.35 / .65) > 0) == (z == 1))
print(f"兩個起點完全相同：後驗機率離 0.5 最多 {same:.1e}；已知真結構與角度的正確率上限 {o:.3f}")
value(acc=acc(w), pmin=float(pi.min()), pmax=float(pi.max()), true=float(z.mean()), same=same, oracle=o)

# K 的比較
free = int(rad.sum()); Ks = [1, 2, 3, 4]; R = 4; LL = np.zeros((4, 4)); lab = {}; fr = {}
for i, K in enumerate(Ks):
    for r in range(R):
        Vk, pk, sk, wk, hk = em(Y, P, logp, seeds(K, np.random.default_rng(10 + r)), 40, s2=s2c); LL[i, r] = hk[-1]; lab[K, r] = wk.sum(2).argmax(1); fr[K, r] = np.sort(pk)[::-1]
best = LL.max(1); bic = -2 * best + np.log(n) * (np.array(Ks) * free + np.array(Ks))
stab = [np.mean([ari(lab[K, i], lab[K, j]) for i in range(R) for j in range(i)]) for K in Ks[1:]]
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3))
ax[0].plot(Ks, best - best[0], "o-"); ax[0].set_title("最大對數概似（相對 K=1）")
ax[1].plot(Ks, bic - bic.min(), "o-", color=ORANGE); ax[1].set_title("BIC（相對最小值）")
ax[2].plot(Ks[1:], stab, "o-", color=GREEN); ax[2].set_ylim(0, 1.05); ax[2].set_title("4 個起點之間的一致程度 ARI")
for q in ax: q.set_xlabel("類別數 K"); q.set_xticks(Ks)
save(fig, "kselect")
for i, K in enumerate(Ks): print(f"K={K}：ΔlogL {best[i]-best[0]:8.1f}，BIC−最小 {bic[i]-bic.min():8.1f}，各類比例 {np.round(fr[K, int(LL[i].argmax())], 2)}")
print("各起點兩兩 ARI：", np.round(stab, 2)); print("K=2 各起點的 ΔlogL：", np.round(LL[1] - best[0], 1))
value(bestK=int(Ks[int(bic.argmin())]), l2=best[1] - best[0], l3=best[2] - best[0], l4=best[3] - best[0], a2=stab[0], a3=stab[1], a4=stab[2], lbad=LL[1].min() - best[0])
