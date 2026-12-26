"""ASPIRE 粒子影像上的 PCA、MPCA、2SDR，並與 rsup_em 套件對照。"""
from time import perf_counter
import numpy as np
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score
from rsup_em.preprocessing.two_sdr import TwoSDR_t, reconstruct_from_2sdr
from _data import particles
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, GRAY
from _sdr import mpca, second_stage, two_sdr

K = 30
def run(snr):
    Y, C, lab = particles(n=1000, L=64, views=K, snr=snr); n = len(Y)
    t = perf_counter(); R = two_sdr(Y, 24, 24); sec = perf_counter() - t
    p0, q0, r, m, X = R["p0"], R["q0"], R["r"], R["mean"], R["X"]
    u, s, v = np.linalg.svd(X.reshape(n, -1), full_matrices=False)
    pca = lambda k: m + ((u[:, :k] * s[:k]) @ v[:k]).reshape(X.shape)
    A, B = R["A"][:, :p0], R["B"][:, :q0]; U = A.T @ X @ B
    f, G, At, Bt, mY = TwoSDR_t(Y, p0, q0, r); pkg = reconstruct_from_2sdr(f, G, At, Bt, mY, (64, 64))   # 套件，同樣的秩
    a, b, _, _ = mpca(X, p0, q0); again = m + second_stage(X, a, b, r)[2]   # 教學版在 (p0,q0) 重新擬合
    err = lambda Z: np.mean((Z - C) ** 2) / np.var(C)
    ari = lambda S: adjusted_rand_score(lab, KMeans(K, n_init=5, random_state=0).fit_predict(S))
    best = min(range(1, 41), key=lambda k: err(pca(k)))                 # 對照乾淨影像挑的，實際做不到
    rec = {"平均影像": np.broadcast_to(m, C.shape), "PCA": pca(r), "PCA*": pca(best), "MPCA": m + A @ U @ B.T, "2SDR": R["rec"], "套件": pkg}
    sc = {"PCA": u[:, :r] * s[:r], "PCA*": u[:, :best] * s[:best], "MPCA": U.reshape(n, -1), "2SDR": R["score"], "套件": f}
    return dict(snr=snr, ranks=(p0, q0, r, best), s2=R["s2"], err={k: err(z) for k, z in rec.items()}, ari={k: ari(z) for k, z in sc.items()},
                rec=rec, sc=sc, Y=Y, C=C, lab=lab, gap=np.linalg.norm(pkg - R["rec"]) / np.linalg.norm(pkg), gap2=np.linalg.norm(pkg - again) / np.linalg.norm(pkg))
D = [run(s) for s in (0.09, 0.06, 0.03)]

# hide
cols = ["平均影像", "PCA", "PCA*", "MPCA", "2SDR", "套件"]
print("SNR  (p0,q0)  r  r*   " + "  ".join(f"{c:>5s}" for c in cols))
for d in D: print(f"{d['snr']:.2f}  {d['ranks'][:2]} {d['ranks'][2]:3d} {d['ranks'][3]:3d}" + "".join(f"{d['err'][c]:8.3f}" for c in cols) + "  相對誤差")
for d in D: print(f"{d['snr']:.2f}                 " + " " * 9 + "".join(f"{d['ari'][c]:8.3f}" for c in cols[1:]) + "  ARI")
print("與套件的相對差：只取前幾行", " ".join(f"{d['gap']:.1e}" for d in D), "；重新擬合", " ".join(f"{d['gap2']:.1e}" for d in D))
fig, ax = plt.subplots(3, 6, figsize=(9, 4.7))
for i, d in enumerate(D):
    lim = np.percentile(d["C"][3], [1, 99.7])
    for j, (t, z) in enumerate((("乾淨", d["C"]), ("含雜訊", d["Y"]), ("PCA", d["rec"]["PCA"]), ("PCA*", d["rec"]["PCA*"]), ("MPCA", d["rec"]["MPCA"]), ("2SDR", d["rec"]["2SDR"]))):
        l = (-3, 3) if j == 1 else lim; show(ax[i, j], z[3], t if i == 0 else "", cmap="gray", vmin=l[0], vmax=l[1])
    ax[i, 0].set_ylabel(f"SNR {d['snr']}")
save(fig, "compare")
d = D[2]; fig, ax = plt.subplots(1, 3, figsize=(9, 3.2))
for a, k in zip(ax, ("PCA", "MPCA", "2SDR")):
    E = TSNE(2, perplexity=30, random_state=0, init="pca").fit_transform(d["sc"][k]); a.scatter(*E.T, c=d["lab"], s=4, cmap="nipy_spectral"); a.set_title(f"{k}，ARI {d['ari'][k]:.2f}"); a.set_xticks([]), a.set_yticks([])
save(fig, "tsne")
key = {"PCA": "p", "PCA*": "b", "MPCA": "m", "2SDR": "t", "平均影像": "z", "套件": "k"}; out = {}
for d, h in zip(D, "963"):
    out |= {f"e{h}{key[c]}": d["err"][c] for c in cols} | {f"a{h}{key[c]}": d["ari"][c] for c in cols[1:]} | {f"p{h}": d["ranks"][0], f"q{h}": d["ranks"][1], f"r{h}": d["ranks"][2], f"b{h}": d["ranks"][3], f"s{h}": d["s2"], f"g{h}": d["gap"], f"h{h}": d["gap2"]}
value(**out)
