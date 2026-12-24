"""focused classification：只遮參考，和先把外部訊號扣掉，差在哪裡？"""
import numpy as np
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, GRAY
from _toy import radon, blobs

def classify(Y, P, a, B, V, s2, iters=30, lam=.05):
    """角度固定的 K 類 EM。B:(d,m) 是遮罩內的像素；V:(K,m) 只有遮罩內的未知數。"""
    PB = P @ B; PtP = np.einsum("aqi,aqj->aij", PB, PB); K = len(V); pi = np.full(K, 1 / K); A = len(P); Ya = Y
    for _ in range(iters):
        d2 = np.stack([np.sum((Ya - np.einsum("nqi,i->nq", PB[a], v)) ** 2, 1) for v in V], 1)
        g = np.log(pi) - d2 / (2 * s2); w = np.exp(g - g.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)      # E 步
        for k in range(K):                                                                                        # M 步
            H = np.einsum("a,aij->ij", np.bincount(a, w[:, k], A), PtP); b = np.einsum("nqi,nq->i", PB[a], w[:, [k]] * Ya)
            V[k] = np.linalg.solve(H + lam * np.trace(H) / len(H) * np.eye(len(H)), b)
        pi = np.maximum(w.mean(0), 1e-9); s2 = np.sum(w * d2) / Y.size
    return w, V

# hide
p, A, n = 24, 60, 2500; P = radon(p, 2 * np.pi * np.arange(A) / A); x = np.arange(p) - (p - 1) / 2; X, Yg = np.meshgrid(x, x)
lig = (-5.5, -5.5); mask = ((X - lig[0]) ** 2 + (Yg - lig[1]) ** 2 < 4.2 ** 2).ravel(); disk = (X ** 2 + Yg ** 2 < 11.5 ** 2).ravel()
E_ = np.eye(p * p); Bm, Bd = E_[:, mask], E_[:, disk]
names = ["整個分子一起分類", "只遮參考", "遮罩加訊號扣除"]; out = np.zeros((4, 3)); orc = np.zeros(4)
for rep in range(4):
    rng = np.random.default_rng(rep); t = rng.uniform(-.7, .7, n); z = (rng.random(n) < .5).astype(int); a = rng.integers(0, A, n)
    V = np.stack([blobs(p, [(0, 0, 3., 1.), (-6, 3, 2, .8), (7 * np.cos(u), 7 * np.sin(u), 2.6, 1.2)] + ([(*lig, 1.6, .9)] if k else [])) for u, k in zip(t, z)])
    clean = np.einsum("nqi,ni->nq", P[a], V); sg = np.sqrt(np.var(clean) / 6); Y = clean + rng.normal(scale=sg, size=clean.shape)
    H = np.einsum("a,aqi,aqj->ij", np.bincount(a, minlength=A), P, P); cons = np.linalg.solve(H + .01 * np.trace(H) / p ** 2 * E_, np.einsum("nqi,nq->i", P[a], Y))
    sub = Y - np.einsum("nqi,i->nq", P[a], np.where(mask, 0, cons))                    # 扣掉遮罩外共識密度的投影
    ini = lambda B: np.stack([cons @ B] * 2) + np.random.default_rng(5).normal(size=(2, B.shape[1])) * .1 * cons.std()
    for j, (D, B) in enumerate(((Y, Bd), (Y, Bm), (sub, Bm))):
        w, U = classify(D, P, a, B, ini(B), np.var(D)); l = w.argmax(1); out[rep, j] = max(np.mean(l == z), np.mean(l != z))
        if rep == 0:
            if j == 0: pics = [cons]
            q = np.zeros((2, p * p)); q[:, mask if j else disk] = U; pics.append(q[0] - q[1] if np.corrcoef(l, z)[0, 1] < 0 else q[1] - q[0])
    b = blobs(p, [(*lig, 1.6, .9)]); pb = P[a] @ b; r = Y - np.einsum("nqi,ni->nq", P[a], V - z[:, None] * b); orc[rep] = np.mean((np.sum(r * pb, 1) > np.sum(pb ** 2, 1) / 2) == z)
m = out.mean(0); fig, ax = plt.subplots(1, 5, figsize=(12, 2.8), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.5]})
show(ax[0], pics[0].reshape(p, p), "共識圖與遮罩"); ax[0].contour(mask.reshape(p, p), [.5], colors=[ORANGE])
for j in range(3): v = pics[j + 1]; show(ax[j + 1], v.reshape(p, p), names[j], cmap="RdBu_r", vmin=-1, vmax=1)
ax[4].barh(range(3), m, color=[GRAY, ORANGE, BLUE], height=.55); ax[4].set_yticks(range(3), ["整個", "只遮參考", "加扣除"]); ax[4].invert_yaxis(); ax[4].axvline(orc.mean(), color=GREEN, ls="--"); ax[4].set_xlim(.45, 1); ax[4].set_title("配體判斷正確率（虛線：上限）")
save(fig, "focus")
for k, v, s in zip(names, m, out.std(0)): print(f"{k}：正確率 {v:.3f} ± {s:.3f}")
print(f"其他部分完全已知時的上限：{orc.mean():.3f}"); value(whole=m[0], ref=m[1], sub=m[2], orc=orc.mean())
