"""動態影像序列：變點平滑、可信區間的涵蓋率，以及窮舉核對。"""
import itertools
import logging; logging.disable()
import numpy as np
from aspire.source import Simulation
from aspire.volume import AsymmetricVolume
from scipy.special import logsumexp
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, GRAY
from _seq import segment_posterior, smooth

L, T = 24, 60
vol = AsymmetricVolume(L=L, C=1, K=32, seed=3, dtype=np.float64).generate()
ang = np.array([[0, .5, 0], [0, .9, .2], [0, 1.3, .5], [0, 1.0, 1.0]])
C = Simulation(n=4, vols=vol, offsets=0, amplitudes=1, angles=ang, dtype=np.float64).clean_images[:].asnumpy().reshape(4, -1)
C = C / C.std()
order = np.repeat([0, 1, 2, 3, 0], [14, 8, 16, 10, 12]); truth = C[order]; cuts = set(np.flatnonzero(np.diff(order)) + 1)

def moments(Y, s2): return Y.mean(), max(Y.var() - s2, .02 * s2)       # 動差法估 mu0、tau2
def fit(Y, s2, rng, k=None):
    """經驗貝氏。k 給定時，先用 MPCA 把每個影格壓成 k×k 再找切點；平滑一律在原始像素上做。"""
    F, v = Y, s2
    if k:
        X = (Y - Y.mean(0)).reshape(T, L, L); B = np.linalg.eigh(np.einsum("nij,nik->jk", X, X))[1][:, -k:]
        for _ in range(20): A = np.linalg.eigh(np.einsum("nij,nkj->ik", X @ B, X @ B))[1][:, -k:]; Z = A.T @ X; B = np.linalg.eigh(np.einsum("nij,nik->jk", Z, Z))[1][:, -k:]
        F = (A.T @ X @ B).reshape(T, -1); v = np.mean(np.diff(F, axis=0) ** 2) / 2   # 挑過的方向雜訊較大，用相鄰影格之差估
    P, _ = max((segment_posterior(F, v, *moments(F, v), p) for p in (.01, .02, .05, .1, .2, .3)), key=lambda x: x[1])   # p 取邊際概似最大
    return P, smooth(Y, s2, *moments(Y, s2), P, 300, rng)

# 核對：T = 9 時把 2⁸ 種切法全部列出來
rng = np.random.default_rng(0); y = rng.normal(size=(9, 3)) + np.repeat([0, 1.5, -1], 3)[:, None]; a = dict(s2=1., mu0=.1, tau2=1.3); p = .2
def seg_log(x):
    m, d = x.shape; K = a["s2"] * np.eye(m) + a["tau2"]; z = x - a["mu0"]
    return -.5 * (d * m * np.log(2 * np.pi) + d * np.linalg.slogdet(K)[1] + np.sum(z * np.linalg.solve(K, z)))
W = {}
for b in itertools.product((0, 1), repeat=8):
    e = [0, *(np.flatnonzero(b) + 1), 9]; W[b] = (sum(seg_log(y[i:j]) for i, j in zip(e, e[1:])) + sum(b) * np.log(p) + (8 - sum(b)) * np.log(1 - p), e)
tot = logsumexp([w for w, _ in W.values()]); brute = np.zeros((9, 9))
for w, e in W.values():
    for i, j in zip(e, e[1:]): brute[i, j - 1] += np.exp(w - tot)
logP, ev = segment_posterior(y, a["s2"], a["mu0"], a["tau2"], p); gap = np.abs(np.exp(logP) - brute).max(); gap2 = abs(ev - tot)

def window(Y, h=3): return np.stack([Y[max(0, t - h):t + h + 1].mean(0) for t in range(T)])
snrs = [0.05, 0.1, 0.3, 1.0]; R = []; rng = np.random.default_rng(1); ends = [0, *sorted(cuts), T]
rmse = lambda Z: np.sqrt(np.mean((Z - truth) ** 2)); cover = lambda lo, hi: np.mean((lo <= truth) & (truth <= hi))
cuts_of = lambda P: np.exp(logsumexp(P, 1))[1:].sum()                # 切點個數的後驗平均，真值 4
for snr in snrs:
    s2 = 1 / snr; one = []
    for rep in range(5):
        Y = truth + np.sqrt(s2) * rng.normal(size=truth.shape)
        known = np.concatenate([np.repeat(Y[i:j].mean(0)[None], j - i, 0) for i, j in zip(ends, ends[1:])])
        P0, (M0, l0, h0) = fit(Y, s2, rng); P, (M, lo, hi) = fit(Y, s2, rng, 4)
        one.append([rmse(Y), rmse(window(Y)), rmse(M0), rmse(M), rmse(known), cover(l0, h0), cover(lo, hi), cuts_of(P0), cuts_of(P)])
        if snr == 0.3 and rep == 0: keep = Y, P, M, lo, hi
    R.append(np.mean(one, 0))
R = np.array(R)
# hide
print(f"窮舉核對：段落機率最大差 {gap:.0e}，對數邊際概似差 {gap2:.0e}\n             均方根誤差                                      95% 區間涵蓋率\n訊雜比   單一影格  移動平均  變點(像素)  變點(降維)  已知切點    像素    降維   切點數(像素/降維)")
for s, a in zip(snrs, R): print(f"{s:5.2f}{a[0]:8.2f}{a[1]:9.3f}{a[2]:11.3f}{a[3]:12.3f}{a[4]:10.3f}{a[5]:10.3f}{a[6]:8.3f}{a[7]:10.1f} /{a[8]:5.1f}")
Y, P, M, lo, hi = keep; change = np.exp(logsumexp(P, 1)); show_t = [3, 17, 21, 30, 43, 55]
fig, ax = plt.subplots(4, 6, figsize=(8.6, 5.6))
for j, t in enumerate(show_t):
    for i, (Z, name) in enumerate(((truth, "真值"), (Y, "單一影格"), (M, "後驗平均"), ((hi - lo) / 2, "區間半寬"))):
        k = dict(cmap="gray", vmin=-1.5, vmax=4.5) if i in (0, 2) else dict(cmap="gray") if i == 1 else dict(cmap="magma", vmin=0, vmax=float(((hi - lo) / 2).max()))
        show(ax[i, j], Z[t].reshape(L, L), f"第 {t} 個影格" if i == 0 else "", **k); j or ax[i, j].set_ylabel(name)
save(fig, "movie")
fig, ax = plt.subplots(1, 2, figsize=(9, 3)); ax[0].bar(np.arange(1, T), change[1:], color=BLUE)
for c in cuts: ax[0].axvline(c, color=ORANGE, ls=":", lw=1.3)
ax[0].set_xlabel("影格"); ax[0].set_ylabel("從這一個影格開始新段落的機率"); px = int(np.argmax(truth.std(0))); t = np.arange(T)
ax[1].plot(t, Y[:, px], ".", color=GRAY, ms=4, label="觀測"); ax[1].fill_between(t, lo[:, px], hi[:, px], color=BLUE, alpha=.25, label="95% 可信區間"); ax[1].plot(t, M[:, px], color=BLUE, label="後驗平均"); ax[1].plot(t, truth[:, px], "--", color=ORANGE, label="真值")
ax[1].set_xlabel("影格"); ax[1].set_ylabel("其中一個像素"); ax[1].legend(fontsize=8, ncol=2); save(fig, "movie-post")
value(gap=gap, **{f"{k}{int(s*100)}": a[i] for s, a in zip(snrs, R) for i, k in enumerate(("r", "w", "x", "m", "o", "cx", "c", "kx", "k"))})
