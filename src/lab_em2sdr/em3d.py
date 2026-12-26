"""由二維投影直接估計三維構形變化：EM-PCA 與 EM-2SDR。"""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import v_measure_score
from _em import em_2sdr, em_pca
from _lab import plt, save, show, value, BLUE, ORANGE, GRAY
from _model import projector, states

D, V, n, P, r, iters = 12, 12, 1500, 3, 5, 30
S = states(D).reshape(3, -1); A = projector(D, V); mean = S.mean(0)
proj = np.einsum("vpd,sd->vsp", A, S, optimize=True); share = (proj - proj.mean(1, keepdims=True)).var() / proj.var()
def data(snr, seed):
    rng = np.random.default_rng(seed); lab, view = rng.integers(0, 3, n), rng.integers(0, V, n)
    diff = proj[view, lab] - proj[view].mean(1); s2 = diff.var() / snr   # 扣掉平均結構的投影，只剩狀態差異
    return (diff + np.sqrt(s2) * rng.normal(size=diff.shape)).astype(np.float32), lab, view, s2

def score(W, Ez, lab):
    """前 r 個主成分做 K 平均；另量真正的狀態差異有多少落在 W 的行空間。"""
    Q = np.linalg.qr(W)[0]; T = Ez @ (Q.T @ W).T; T = T - T.mean(0); u, s, v = np.linalg.svd(T, full_matrices=False); k = min(r, W.shape[1])
    dS = (S - mean).T; got = np.sum((Q.T @ dS) ** 2) / np.sum(dS ** 2)
    return v_measure_score(lab, KMeans(3, n_init=10, random_state=0).fit_predict(u[:, :k] * s[:k])), got, u[:, :2] * s[:2], Q @ v[0]

snrs = [0.1, 0.05, 0.02, 0.01]; res = {}
for snr in snrs:
    for seed in range(2):
        I, lab, view, s2 = data(snr, seed); start = I.var()
        a = score(*em_pca(I, view, A, r, iters, np.random.default_rng(seed), start)[:2], lab)
        b = score(*em_2sdr(I, view, A, P, iters, np.random.default_rng(seed), start)[:2], lab); res[snr, seed] = (a, b, lab)

# hide
m = np.array([[[res[s, k][j][q] for k in range(2)] for j in (0, 1)] for s in snrs for q in (0, 1)]).reshape(4, 2, 2, 2)   # snr, 指標, 方法, 種子
print(f"自由參數：EM-PCA {D**3*r}，EM-2SDR 的因子 {3*D*P}；狀態差異占乾淨影像變異的 {share:.1%}\n訊雜比    V-measure（兩次平均）     抓到的狀態差異\n          EM-PCA  EM-2SDR      EM-PCA  EM-2SDR")
for i, s in enumerate(snrs): print(f"{s:5.2f}{m[i,0,0].mean():11.3f}{m[i,0,1].mean():9.3f}{m[i,1,0].mean():12.3f}{m[i,1,1].mean():9.3f}")
fig, ax = plt.subplots(1, 3, figsize=(9.2, 3))
for j, (c, t) in enumerate(((ORANGE, "EM-PCA"), (BLUE, "EM-2SDR"))):
    ax[0].plot(snrs, m[:, 0, j].mean(1), "o-", color=c, label=t); ax[0].plot(np.repeat(snrs, 2), m[:, 0, j].ravel(), ".", color=c, alpha=.45, ms=5)
    a = res[0.05, 0]; ax[j + 1].scatter(*a[j][2].T, c=np.array([GRAY, BLUE, ORANGE])[a[2]], s=4); ax[j + 1].set_title(f"{t}，SNR 0.05"); ax[j + 1].set_xlabel("第一主成分"); ax[j + 1].set_ylabel("第二主成分")
ax[0].set_xscale("log"); ax[0].set_xticks(snrs, [str(s) for s in snrs]); ax[0].minorticks_off(); ax[0].set_xlabel("狀態差異的訊雜比"); ax[0].set_ylabel("V-measure"); ax[0].set_ylim(-.03, 1.05); ax[0].legend(fontsize=9); save(fig, "em3d")
d = (S[2] - S[0]).reshape(D, D, D); fig, ax = plt.subplots(1, 4, figsize=(9, 2.5))
for a, v, t in zip(ax, (S[0].reshape(D, D, D), d, res[0.05, 0][0][3].reshape(D, D, D), res[0.05, 0][1][3].reshape(D, D, D)), ("主體", "狀態 2 − 狀態 0", "EM-PCA 第一特徵密度圖", "EM-2SDR 第一特徵密度圖")):
    v = v.sum(0); v = v * np.sign(np.sum(v * d.sum(0))) if t[:2] == "EM" else v; show(a, v, t, cmap="RdBu_r", vmin=-abs(v).max(), vmax=abs(v).max())
save(fig, "eigvol")
value(**{f"{k}{int(s*100)}{q}": m[i, qi, j].mean() for i, s in enumerate(snrs) for qi, q in enumerate("vg") for j, k in enumerate(("p", "t"))}, np=D ** 3 * r, nt=3 * D * P, share=share)
