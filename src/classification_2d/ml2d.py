"""ML2D：類別、平面內角度、位移都當成隱藏變數的 EM。"""
import numpy as np
from _cl import Poses, make_data, register

def ml2d(Y, K, P, iters=25, seed=0, trace=None):
    n, L = len(Y), Y.shape[-1]; F = Y.reshape(n, -1); F = F * P.mask; d = P.mask.sum(); yy = (F ** 2).sum(1)
    rng = np.random.default_rng(seed); A = np.stack([Y[c].mean(0) for c in np.array_split(rng.permutation(n), K)])
    s2 = yy.mean() / d; pi = np.full(K, 1 / K); ll = []                               # 起點：隨機子集的平均
    for it in range(iters):
        T = P.forward(A * P.mask.reshape(L, L)).reshape(K * P.G, -1) * P.mask         # 所有模板 g·A_k
        # E 步：log[ π_k p(y_i | k, g) ]，再對所有 (k, g) 正規化
        E = -(yy[:, None] - 2 * F @ T.T + (T ** 2).sum(1)) / (2 * s2) + np.repeat(np.log(pi / P.G), P.G)
        m = E.max(1, keepdims=True); W = np.exp(E - m); q = W.sum(1, keepdims=True); W /= q
        ll.append(float((m + np.log(q)).sum() - n * d / 2 * np.log(2 * np.pi * s2)))
        r = W.reshape(n, K, P.G).sum(2)                                                # 每張影像屬於各類的機率
        if trace is not None: trace.append((A.copy(), r.copy(), ll[-1]))
        # M 步：把影像依權重擺正後平均；σ² 是殘差的加權平均
        S = (W.T @ F).reshape(K, P.npsi, len(P.t), L, L); M = r.sum(0)
        A = P.adjoint(S) / np.maximum(M, 1e-9)[:, None, None]
        s2 = float((yy.sum() - 2 * np.sum((W.T @ F) * T) + W.sum(0) @ (T ** 2).sum(1)) / (n * d)); pi = np.maximum(M, 1e-9) / n
    return A, r, np.array(ll), s2

# hide
if __name__ == "__main__":
    import time
    from sklearn.metrics import adjusted_rand_score as ari
    from _lab import plt, save, show, steps, value, BLUE, ORANGE, GREEN, GRAY
    Y, z, psi, t, true, sig = make_data(); P = Poses(Y.shape[-1]); t0 = time.time(); runs = []
    print(f"{len(Y)} 張 {P.L}×{P.L} 影像，5 個方向，SNR 0.1；每類 {P.G} 個姿態")
    for s in range(4):
        tr = []; A, r, ll, s2 = ml2d(Y, 5, P, 22, s, tr); c = r.argmax(1); runs.append((ll, ari(z, c), tr, A, s2))
        print(f"起點 {s}：對數概似（減去最低者前）{ll[-1]:.0f}，ARI {runs[-1][1]:.2f}，各類張數 {np.bincount(c, minlength=5)}，平均最大機率 {r.max(1).mean():.2f}")
    sec = (time.time() - t0) / 88; b = int(np.argmax([q[0][-1] for q in runs])); ll, a, tr, A, s2 = runs[b]
    print(f"概似最高的是起點 {b}；σ² 估計 {s2:.2f}，真值 {sig**2:.2f}；每輪 {sec:.2f} 秒")
    value(best=a, worst=min(q[1] for q in runs), s2=s2, s2t=sig ** 2, sec=sec, b=b, G=P.G)
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3)); top = max(q[0][-1] for q in runs)
    for s, (q, c) in enumerate(zip(runs, (BLUE, ORANGE, GRAY, GREEN))):
        ax[0].plot(q[0][1:] - top, color=c, label=f"起點 {s}"); ax[1].plot([ari(z, k[1].argmax(1)) for k in q[2]], color=c)
    ax[0].set_ylim(-3000, 200); ax[0].set_title("對數概似（與最佳者的差）"); ax[1].set_title("和真類別的 ARI"); ax[1].set_ylim(0, 1.02); ax[0].legend(fontsize=9)
    for q in ax: q.set_xlabel("迭代")
    save(fig, "ml2d")
    lab, _, _ = register(A, true, P); frames = []
    txt = {0: "起點是隨機子集的平均。角度沒有對齊，五張都是一團圓形的模糊。", 1: "只更新一次，平均仍然接近圓形，但各類已經有微小的差異。"}
    for it in [0, 1, 2, 4, 6, 8, 11, 15, 21]:
        Ak, r, l = tr[it]; fig, ax = plt.subplots(1, 6, figsize=(10, 2.3), width_ratios=[1] * 5 + [1.35]); M = r.sum(0)
        for k in range(5): show(ax[k], Ak[k] * P.mask.reshape(P.L, P.L), f"{M[k]:.0f} 張")
        ax[5].hist(r.max(1), np.linspace(.2, 1, 17), color=BLUE); ax[5].set_ylim(0, len(Y)); ax[5].set_title("最大類別機率")
        e = ari(z, r.argmax(1)); frames.append((fig, txt.get(it, f"第 {it} 輪：和真類別的 ARI 是 {e:.2f}，每張影像的最大類別機率平均 {r.max(1).mean():.2f}。"), [4, 5] if it % 2 else [6, 7, 8]))
    steps("ml2d-steps", frames, """
        ML2D(影像 y_1..n, 類別數 K, 姿態格點 G)
          每類平均 A_k ← 隨機子集的平均；σ²、π_k 設初值
          repeat
            for each 影像 i、類別 k、姿態 g
              w[i,k,g] ∝ π_k · exp(−‖y_i − g·A_k‖² / 2σ²)
            A_k ← Σ_i Σ_g w[i,k,g] · g⁻¹·y_i / Σ_i Σ_g w[i,k,g]
            π_k ← 第 k 類的權重總和 / n
            σ² ← 加權殘差平方和 / (n·d)
          until 概似不再增加
          return A, w
    """)
