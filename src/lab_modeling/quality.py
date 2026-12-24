"""密度圖品質指標：同一個模型、不同的銳化與雜訊，看指標彼此是否一致。"""
import numpy as np
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from _lab import plt, save, show, value, BLUE, ORANGE, RED, GRAY
from _chain import two_helices, gemmi_map, sample

SIZE, STEP = 48.0, 1.0
at = two_helices(); xyz = np.concatenate(list(at.values()))
ref = gemmi_map(at, SIZE, STEP, 25.0)                            # 由模型算出的參考圖
n = ref.shape[0]
f = np.fft.fftfreq(n, STEP); k2 = f[:, None, None] ** 2 + f[None, :, None] ** 2 + f[None, None, :] ** 2
k = np.sqrt(k2); shell = np.rint(k * n * STEP).astype(int)
F0 = np.fft.fftn(ref)
near = gemmi_map(at, SIZE, STEP, 60.0); mask = near > 0.12 * near.max()
rng = np.random.default_rng(0)
dirs = rng.normal(size=(40, 3)); dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
rad = np.arange(0, 2.01, .25)


def cc(a, b):
    return np.corrcoef(a.ravel(), b.ravel())[0, 1]


def metrics(V, F):
    num = np.bincount(shell.ravel(), (F * F0.conj()).real.ravel())
    den = np.sqrt(np.bincount(shell.ravel(), (abs(F) ** 2).ravel()) * np.bincount(shell.ravel(), (abs(F0) ** 2).ravel()))
    fsc = (num / den)[1:n // 2]
    low = np.flatnonzero(fsc < .5)
    cut = (low[0] + 1 if low.size else n // 2) / (n * STEP)      # model-map FSC 降到 0.5 的頻率
    prof = np.stack([sample(V, xyz[:, None] + r * dirs[None], STEP).reshape(len(xyz), -1).mean(1) for r in rad], 1)
    g = np.exp(-rad ** 2 / (2 * .6 ** 2))                        # Q-score 的參考剖面
    P = prof - prof.mean(1, keepdims=True); g = g - g.mean()
    q = np.mean(P @ g / np.linalg.norm(P, axis=1) / np.linalg.norm(g))
    t, t0 = np.sort(V.ravel())[-1500], np.sort(ref.ravel())[-1500]
    pk = (V > t) | (ref > t0)
    bg = V[~mask]
    return [cc(V, ref), cc(V[mask], ref[mask]), cc(V[pk], ref[pk]), cut, q, sample(V, xyz, STEP).mean() / bg.std()]


NAMES = ["CC（整箱）", "CC（遮罩內）", "CC（峰值區）", "model-map FSC=0.5", "剖面分數", "原子處訊號雜訊比"]
rows, info = [], []
for blur in (40, 80, 120):
    for sn in (0.05, 0.1, 0.2):
        base = gemmi_map(at, SIZE, STEP, blur)
        y = np.fft.fftn(base + rng.normal(scale=sn * base.max(), size=base.shape))
        for sharp in (-40, 0, 40, 80, 120):                      # 正值代表銳化，最後都低通到約 3 Å
            F = y * np.exp(sharp * k2 / 4 - (k * 3) ** 8 * (k < .6) - 25 * (k >= .6))
            rows.append(metrics(np.fft.ifftn(F).real, F)); info.append((blur, sn, sharp))
M, info = np.array(rows), np.array(info)
C = spearmanr(M).statistic
Z = linkage(squareform(1 - C, checks=False), "average")
grp = fcluster(Z, .4, "distance")
print(f"{len(M)} 張圖，指標兩兩的等級相關係數")
print(np.round(C, 2))
print("階層式分群（切在 0.4）：", {a: int(b) for a, b in zip(NAMES, grp)})
i = (info[:, 0] == 80) & (info[:, 1] == .1)
print("\n模糊 80 Å²、雜訊 0.1，銳化量 -40 0 40 80 120")
for a, c in zip(NAMES, M[i].T):
    print(f"  {a:<18s}", np.round(c, 3))
best = [int(info[i][j, 2]) for j in M[i].argmax(0)]
print("各指標選出的銳化量", best)
value(nmap=len(M), fscspan=np.ptp(M[i][:, 3]), cmin=C.min(), best0=best[0], best1=best[1], best2=best[2], best3=best[3], best4=best[4], best5=best[5])

# hide
fig, ax = plt.subplots(1, 3, figsize=(12.8, 4))
im = ax[0].imshow(C, vmin=-1, vmax=1, cmap="RdBu_r"); ax[0].set_xticks(range(6), range(1, 7)); ax[0].set_yticks(range(6), [f"{j + 1} {a}" for j, a in enumerate(NAMES)], fontsize=9)
for a in range(6):
    for b in range(6):
        ax[0].text(b, a, f"{C[a, b]:.1f}", ha="center", va="center", fontsize=8.5, color="white" if abs(C[a, b]) > .6 else "black")
ax[0].set_title("等級相關")
dendrogram(Z, labels=[str(j + 1) for j in range(6)], ax=ax[1], color_threshold=0, above_threshold_color=BLUE); ax[1].set(title="階層式分群", ylabel="1 − 相關係數")
S = M[i]; S = np.where(np.ptp(S, axis=0) < 1e-9, .5, (S - S.min(0)) / np.ptp(S, axis=0).clip(1e-9))    # 不變的指標畫在 0.5
for j, a in enumerate(NAMES):
    ax[2].plot([-40, 0, 40, 80, 120], S[:, j], "o-", ms=4, label=f"{j + 1}")
ax[2].set(xlabel="銳化量（Å²）", ylabel="指標（縮放到 0–1）", title="同一張圖改變銳化量"); ax[2].legend(ncol=2, fontsize=9)
save(fig, "quality")
