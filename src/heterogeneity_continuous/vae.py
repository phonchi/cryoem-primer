"""手寫的小型 VAE：解碼器輸出結構，經過已知的投影再和影像比較。"""
import numpy as np
from _lab import plt, save, show, steps, value, BLUE, ORANGE, GREEN, GRAY
from _spa import project, random_rotations

def init(sizes, rng): return [[rng.normal(size=(a, b)) / np.sqrt(a), np.zeros(b)] for a, b in zip(sizes, sizes[1:])]

def fwd(net, x):
    """tanh 網路；回傳每一層的輸入，反向傳播時要用。"""
    h = [x]
    for j, (W, b) in enumerate(net): x = x @ W + b; x = np.tanh(x) if j < len(net) - 1 else x; h.append(x)
    return h

def back(net, h, g):
    """g 是損失對輸出的梯度；回傳參數的梯度與對輸入的梯度。"""
    G = []
    for j in range(len(net) - 1, -1, -1):
        if j < len(net) - 1: g = g * (1 - h[j + 1] ** 2)
        G.append([h[j].T @ g, g.sum(0)]); g = g @ net[j][0].T
    return G[::-1], g

def elbo_grad(enc, dec, e, M, b, c, s2, eps):
    """e 是編碼器的輸入；M=AᵀA、b=Aᵀy、c=|y|²，所以 |y − A v|² = vᵀMv − 2vᵀb + c。"""
    n = len(e); he = fwd(enc, e); m, lv = np.split(he[-1], 2, 1)
    z = m + np.exp(lv / 2) * eps                                              # 重參數化
    hd = fwd(dec, z); v = hd[-1]; Mv = np.einsum("nij,nj->ni", M, v)          # 解碼出密度圖，投影後與影像比較
    rec = (np.sum(v * (Mv - 2 * b), 1) + c) / (2 * s2); kl = .5 * np.sum(m ** 2 + np.exp(lv) - lv - 1, 1)
    Gd, gz = back(dec, hd, (Mv - b) / s2 / n)                                 # 梯度先傳過解碼器，再傳到 z
    gm = gz + m / n; gv = gz * eps * np.exp(lv / 2) / 2 + .5 * (np.exp(lv) - 1) / n
    Ge, _ = back(enc, he, np.concatenate([gm, gv], 1))
    return np.mean(rec + kl), Ge, Gd

class Adam:
    def __init__(s, net, lr): s.net, s.lr, s.t = net, lr, 0; s.m = [[0 * a for a in l] for l in net]; s.v = [[0 * a for a in l] for l in net]
    def step(s, G, scale=1.):
        s.t += 1
        for l, g, m, v in zip(s.net, G, s.m, s.v):
            for k in (0, 1):
                m[k] = .9 * m[k] + .1 * g[k]; v[k] = .999 * v[k] + .001 * g[k] ** 2
                l[k] -= scale * s.lr * m[k] / (1 - .9 ** s.t) / (np.sqrt(v[k] / (1 - .999 ** s.t)) + 1e-8)

# hide
from scipy.stats import spearmanr
rng = np.random.default_rng(3); L, n = 16, 3000; g = np.arange(-7.2, 7.3, 2.4); ctr = np.array([(u, v, w) for u in g for v in g for w in g if u * u + v * v + w * w <= 6.9 ** 2]); d = len(ctr); bw = 1.7
x = np.arange(L) - L // 2; Zg, Yg, Xg = np.meshgrid(x, x, x, indexing="ij"); ball = lambda c, w, a: a * np.exp(-((Xg - c[0]) ** 2 + (Yg - c[1]) ** 2 + (Zg - c[2]) ** 2) / (2 * w * w))
Q, Rq = np.linalg.qr(np.stack([ball(c, bw, 1.).ravel() for c in ctr], 1)); T = np.linalg.inv(Rq); wm = np.radians(70); t = rng.uniform(-wm, wm, n); R = random_rotations(n, rng)
obj = lambda u: ball((0, 0, 0), 2.4, 1.) + ball((-4, 1, 1), 1.9, 1.) + ball((4.6 * np.cos(u), 4.6 * np.sin(u), 0), 1.9, 1.3); C = np.zeros((n, 3, 3)); C[:, 1] = (-4, 1, 1); C[:, 2] = np.stack([4.6 * np.cos(t), 4.6 * np.sin(t), 0 * t], 1)
X = project(R, L, None, C, np.array([2.4, 1.9, 1.9]), np.array([1., 1., 1.3])); s2 = X.var(); Y = X + rng.normal(scale=np.sqrt(s2), size=X.shape); M = np.zeros((n, d, d), np.float32); b = np.zeros((n, d)); c = np.sum(Y ** 2, (1, 2)) - L * L * s2
for i in range(n):
    q = (R[i] @ ctr.T).T; gx = np.exp(-(x[None] - q[:, :1]) ** 2 / (2 * bw ** 2)); gy = np.exp(-(x[None] - q[:, 1:2]) ** 2 / (2 * bw ** 2)); P = np.sqrt(2 * np.pi) * bw * (gy[:, :, None] * gx[:, None, :]).reshape(d, -1).T @ T; M[i] = P.T @ P; b[i] = P.T @ Y[i].ravel()
V = np.stack([obj(u).ravel() for u in t]) @ Q; H = M.sum(0).astype(float); mu = np.linalg.solve(H + 1e-4 * np.trace(H) / d * np.eye(d), b.sum(0)); r0 = b - M @ mu; E = r0 / r0.std(0)
enc, dec = init([d, 64, 64, 2], rng), init([1, 48, 48, d], rng); dec[-1][0] *= .1; dec[-1][1] = mu.copy(); enc[-1][0] *= .1; oe, od = Adam(enc, 2e-3), Adam(dec, 2e-3); frames = []; hist = []
pseudo = """# 每一輪取一小批影像 y，已知投影 A
m, s ← 編碼器(y)
z ← m + s·ε,  ε ~ N(0, I)
V ← 解碼器(z)
loss ← |y − A V|²/2σ² + KL(N(m,s²) | N(0,1))
反向傳播，更新兩個網路"""
vol = lambda v: (Q @ v).reshape(L, L, L).sum(0)
def frame():
    m = fwd(enc, E)[-1][:, 0]; fig, ax = plt.subplots(1, 5, figsize=(12.5, 2.7), gridspec_kw={"width_ratios": [1.5, 1, 1, 1, 1.4]}); ax[0].scatter(np.degrees(t[::2]), m[::2], s=3, color=BLUE); ax[0].set_title("潛在座標對真實轉角（度）"); ax[0].set_ylim(-3.5, 3.5); q = np.quantile(m, [.03, .5, .97])
    for a_, v, nm in zip(ax[1:4], fwd(dec, q[:, None])[-1], ("z 的 3% 分位", "中位數", "97% 分位")): show(a_, vol(v), nm, vmin=0, vmax=8)
    ax[4].plot(range(1, len(hist) + 1), hist, color=ORANGE); ax[4].set_title("−ELBO（每張影像，減去常數）"); ax[4].set_xlim(0, 40); ax[4].set_xlabel("輪數"); return fig
txt = {0: "起點：解碼器輸出共識結構，幾乎和 z 無關；編碼器的輸出也沒有意義。", 1: "第 1 輪：每張影像已經給解碼器一點梯度。", 3: "第 3 輪：潛在座標開始和轉角有關。", 8: "第 8 輪：兩端的結構分開，臂在不同位置。", 20: "第 20 輪：中間的結構也清楚了，不是兩端的疊影。", 40: "第 40 輪：停止。潛在座標隨轉角單調改變，但刻度與正負號都是任意的。"}
frames.append((frame(), txt[0], [1])); N = 40
for ep in range(1, N + 1):
    idx = rng.permutation(n); l_ = []
    for k in range(0, n, 100): j = idx[k:k + 100]; l, Ge, Gd = elbo_grad(enc, dec, E[j], M[j], b[j], c[j], s2, rng.normal(size=(100, 1))); f_ = .2 if ep > 32 else 1.; oe.step(Ge, f_); od.step(Gd, f_); l_.append(l)
    hist.append(np.mean(l_))
    if ep in txt: frames.append((frame(), txt[ep], [2, 3, 4, 5, 6]))
steps("vae-steps", frames, pseudo); m, lv = np.split(fwd(enc, E)[-1], 2, 1); tot = np.mean(np.sum((V - V.mean(0)) ** 2, 1)); err = lambda A: np.mean(np.sum((A - V) ** 2, 1)) / tot
gz = np.linspace(-4, 4, 161); h = gz[1] - gz[0]; Dg = fwd(dec, gz[:, None])[-1]; ll = np.stack([-(np.einsum("gi,ij,gj->g", Dg, M[i], Dg, optimize=True) - 2 * Dg @ b[i] + c[i]) / (2 * s2) for i in range(n)])      # 格點上的 log p(y|z)
lj = ll - gz ** 2 / 2 - .5 * np.log(2 * np.pi); mx = lj.max(1, keepdims=True); post = np.exp(lj - mx); logp = np.log(post.sum(1) * h) + mx[:, 0]; post /= post.sum(1, keepdims=True); zb = post @ gz; nodes, wq = np.polynomial.hermite_e.hermegauss(15); wq = wq / wq.sum()
def el(mm, ss): x_ = np.clip((mm[:, None] + ss[:, None] * nodes + 4) / h, 0, 159.999); i0 = x_.astype(int); fr = x_ - i0; r_ = np.arange(n)[:, None]; return (ll[r_, i0] * (1 - fr) + ll[r_, i0 + 1] * fr) @ wq - .5 * (mm ** 2 + ss ** 2 - 1) + np.log(ss)
ev = el(m[:, 0], np.exp(lv[:, 0] / 2)); best = ev.copy(); psd = np.sqrt(np.maximum(post @ gz ** 2 - zb ** 2, 1e-4))
for ds in np.linspace(-1, 1, 9):
    for f_ in np.geomspace(.6, 1.5, 9): best = np.maximum(best, el(zb + ds * psd, psd * f_))
A0, A1, A2 = logp.mean(), best.mean(), ev.mean(); print(f"3,000 張影像，近似族誤差 {A0 - A1:.3f}，攤銷誤差 {A1 - A2:.3f}（每張影像，nat）"); value(fam=A0 - A1, am=A1 - A2)
def ppca(r, it=30):
    W = np.random.default_rng(1).normal(size=(d, r)) * .1
    for _ in range(it):
        MW = M @ W; Gi = np.linalg.inv(np.einsum("ir,nis->nrs", W, MW) + s2 * np.eye(r)); z = np.einsum("nrs,ns->nr", Gi, r0 @ W); Cz = np.einsum("nr,ns->nrs", z, z) + s2 * Gi; Hw = np.einsum("nrs,nij->risj", Cz, M, optimize=True).reshape(r * d, -1); W = np.linalg.solve(Hw + 1e-4 * np.trace(Hw) / len(Hw) * np.eye(len(Hw)), (z.T @ r0).ravel()).reshape(r, d).T
    return mu + z @ W.T, z
sp = lambda q: abs(spearmanr(q, t)[0]); P1, z1 = ppca(1); P3, _ = ppca(3); Qe, Qp = fwd(dec, m)[-1], post @ Dg
print(f"座標與轉角的 Spearman：PPCA {sp(z1[:, 0]):.3f}，VAE 編碼器 {sp(m[:, 0]):.3f}，同一解碼器的真後驗平均 {sp(zb):.3f}"); print(f"結構誤差（除以總變異）：平均結構 {err(mu[None]):.3f}，PPCA r=1 {err(P1):.3f}，r=3 {err(P3):.3f}，VAE 1 維 {err(Qe):.3f}，VAE 改用真後驗 {err(Qp):.3f}")
value(sp1=sp(z1[:, 0]), spe=sp(m[:, 0]), spp=sp(zb), e0=err(mu[None]), e1=err(P1), e3=err(P3), ee=err(Qe), ep=err(Qp))
fig, ax = plt.subplots(3, 5, figsize=(9.5, 5.8))
for j, u in enumerate(np.radians([-65, -32, 0, 32, 65])):
    k = np.argsort(abs(t - u))[:60]; show(ax[0, j], obj(u).sum(0), f"{np.degrees(u):.0f}°", vmin=0, vmax=8); show(ax[1, j], vol(P1[k].mean(0)), vmin=0, vmax=8); show(ax[2, j], vol(fwd(dec, np.array([[np.median(m[k])]]))[-1][0]), vmin=0, vmax=8)
for a_, s_ in zip(ax[:, 0], ("真實結構", "PPCA，r = 1", "VAE，1 維")): a_.set_ylabel(s_)
save(fig, "vae")
