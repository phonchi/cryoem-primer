"""Neighbor2Neighbor：從一張影像抽兩張小圖互相當目標，正則項補回鄰居之間的訊號差。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GRAY
from _den import views, offsets, lag, fit, apply

def pick(shape, rng):
    """每個 2×2 小格隨機挑兩個相鄰像素，回傳兩張小圖在原圖中的索引。"""
    n, L, _ = shape; h = L // 2
    pairs = np.array([[0, 1], [2, 3], [0, 2], [1, 3], [1, 0], [3, 2], [2, 0], [3, 1]])       # 格內編號 0 1 / 2 3
    c = pairs[rng.integers(8, size=(n, h, h))]
    base = (2 * np.arange(h)[:, None] * L + 2 * np.arange(h)[None])[None]
    g = [base + (c[..., i] // 2) * L + c[..., i] % 2 for i in (0, 1)]
    return lambda im, i: np.take_along_axis(im.reshape(n, -1), g[i].reshape(n, -1), 1).reshape(n, h, h)

def nei2nei(y, off, gam, rng, iters=60):
    """min ‖f(g₁y) − g₂y‖² + γ‖f(g₁y) − g₂y − (g₁f(y) − g₂f(y))‖²；和論文一樣，括號內的 f(y) 不傳梯度，
    所以每輪等於把目標換成 g₂y + γ/(1+γ)·(g₁f(y) − g₂f(y)) 再做一次最小平方。"""
    g = pick(y.shape, rng); s1, s2 = g(y, 0), g(y, 1).ravel()
    A = np.stack([lag(s1, *o).ravel() for o in off], 1)
    D = np.stack([(g(lag(y, *o), 0) - g(lag(y, *o), 1)).ravel() for o in off], 1)          # g₁f(y) − g₂f(y) = D w
    G = np.linalg.inv(A.T @ A); a, M = G @ (A.T @ s2), G @ (A.T @ D); w = a
    for _ in range(iters):
        w = a + gam / (1 + gam) * M @ w
    return w

# hide
rng = np.random.default_rng(4); off = offsets(3); gams = [0, .25, .5, 1, 2, 4, 8, 16]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
for snr, k, c in ((4.0, "hi", BLUE), (.25, "lo", ORANGE)):
    s = snr ** -.5; xt, xe = views(200, rng), views(150, rng); yt, ye = xt + s * rng.normal(size=xt.shape), xe + s * rng.normal(size=xe.shape)
    gp = pick(xe.shape, rng); gt = pick(xt.shape, rng); xs, ys = gp(xe, 0), gp(ye, 0)
    W = [nei2nei(yt, off, g, np.random.default_rng(5)) for g in gams]
    small = [np.mean((apply(w, ys, off) - xs) ** 2) for w in W]; full = [np.mean((apply(w, ye, off) - xe) ** 2) for w in W]
    bs = np.mean((apply(fit(gt(yt, 0), gt(xt, 0), off), ys, off) - xs) ** 2)                    # 同尺度、有乾淨目標
    bf = np.mean((apply(fit(yt, xt + s * rng.normal(size=xt.shape), off), ye, off) - xe) ** 2)
    for a, R, b in ((ax[0], small, bs), (ax[1], full, bf)):
        a.plot(range(len(gams)), np.array(R) / b, "o-", color=c, label=f"SNR = {snr:g}")
    gap = np.mean((gp(xe, 0) - gp(xe, 1)) ** 2); js, jf = int(np.argmin(small)), int(np.argmin(full))
    print(f"SNR={snr:g}：鄰居訊號差的平方平均 {gap:.3f}（雜訊變異數 {s*s:.2f}）")
    print(f"   小圖上：有乾淨目標 {bs:.4f}；γ=0 {small[0]:.4f}；最好 γ={gams[js]} {small[js]:.4f}")
    print(f"   原圖上：Noise2Noise {bf:.4f}；γ=0 {full[0]:.4f}；最好 γ={gams[jf]} {full[jf]:.4f}")
    value(**{f"{k}_gap": gap, f"{k}_s0": small[0] / bs, f"{k}_sb": small[js] / bs, f"{k}_sg": gams[js], f"{k}_f0": full[0] / bf, f"{k}_fb": full[jf] / bf, f"{k}_fg": gams[jf], f"{k}_f2": full[4] / bf})
for a, t in zip(ax, ("在訓練時的小圖上", "用到原圖上")):
    a.axhline(1, color=GRAY, lw=1, ls=":"); a.set_xticks(range(len(gams)), gams); a.set_xlabel("正則項權重 γ"); a.set_title(t)
ax[0].set_ylabel("誤差 ÷ 同尺度參考做法的誤差"); ax[0].legend(fontsize=9)
save(fig, "nei2nei")
