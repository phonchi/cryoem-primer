"""FSC 的抽樣分布：Fisher z、信賴區間，以及遮罩減少的有效係數。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, RED, GRAY
from _fsc import shells, fsc

def fsc_interval(c, n, neff=1.0, z=1.96):
    """n：殼內係數個數（含 Friedel 對），等於獨立實數對的個數；neff：遮罩造成的折扣。"""
    se = 1 / np.sqrt(np.maximum(n * neff - 3, 1))
    return np.tanh(np.arctanh(c) - z * se), np.tanh(np.arctanh(c) + z * se)

def neff_mask(m, shell):
    """遮罩之後，殼內有效獨立係數的比例。shell：這一殼的 0/1 指標（fftn 排列）。"""
    M2 = abs(np.fft.fftn(m ** 2)) ** 2                                # 係數共變異數的平方，只和頻率差有關
    pairs = np.fft.ifftn(abs(np.fft.fftn(shell)) ** 2).real           # 每個頻率差在殼內有幾對
    return shell.sum() * M2.flat[0] / np.sum(M2 * pairs)

# hide
rng = np.random.default_rng(2); L = 32; s = shells(L); n = np.bincount(s.ravel())[: L // 2]; reps = 400
x = np.arange(L) - L // 2; rr = np.sqrt(sum(g ** 2 for g in np.meshgrid(x, x, x, indexing="ij")))
soft = lambda R, w: np.clip(.5 + .5 * np.cos(np.pi * np.clip((rr - R) / w, 0, 1)), 0, 1) * (rr < R + w)
masks = {"不遮": np.ones((L,) * 3), "半徑 10": soft(9, 3), "半徑 6": soft(5, 3)}
rho = np.clip(1.05 - np.arange(L // 2) / 14, 0.0, .95)
gain = np.sqrt(rho / (1 - rho)); G = np.where(s < L // 2, gain[np.minimum(s, L // 2 - 1)], 0)
out = {k: [] for k in masks}; sig = []
for _ in range(reps):
    a, b, c = (rng.normal(size=(L,) * 3) for _ in range(3))
    for k, m in masks.items(): out[k].append(fsc(a * m, b * m, s))
    Sg = np.fft.ifftn(np.fft.fftn(c) * G).real; sig.append(fsc(a + Sg, b + Sg, s))
sig = np.array(sig); sd = {k: np.std(v, 0) for k, v in out.items()}; mean = {k: np.mean(v, 0) for k, v in out.items()}
ne = {k: np.array([neff_mask(m, (s == i).astype(float)) for i in range(L // 2)]) for k, m in masks.items()}
crude = lambda m: np.sum(m ** 2) ** 2 / (m.size * np.sum(m ** 4))
fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.5)); k = np.arange(L // 2)
i = 6; h = sig[:, i]; ax[0].hist(np.arctanh(h), 28, density=True, color="#a9c5ee")
zz = np.linspace(np.arctanh(h).min(), np.arctanh(h).max(), 200); se = 1 / np.sqrt(n[i] - 3)
ax[0].plot(zz, np.exp(-(zz - np.arctanh(rho[i])) ** 2 / 2 / se ** 2) / se / np.sqrt(2 * np.pi), color=BLUE); ax[0].set_title(f"第 {i} 殼的 arctanh(FSC)"); ax[0].set_yticks([])
lo, hi = fsc_interval(sig[0], n); ax[1].fill_between(k[1:], lo[1:], hi[1:], color="#cfe0f7"); ax[1].plot(k[1:], sig[0][1:], color=BLUE, label="一次資料"); ax[1].plot(k[1:], rho[1:], "--", color=GRAY, label="母體值"); ax[1].legend(fontsize=9); ax[1].set_title("95% 信賴區間")
for (name, m), c in zip(masks.items(), (GRAY, BLUE, ORANGE)):
    ax[2].semilogy(k[3:], sd[name][3:], "o", ms=4, color=c, label=name); ax[2].semilogy(k[3:], 1 / np.sqrt(n[3:] * ne[name][3:]), color=c, lw=1.3)
ax[2].set_title("純雜訊 FSC 的標準差"); ax[2].legend(fontsize=9)
for a in ax[1:]: a.set_xlabel("殼層")
save(fig, "sampling")
cov = np.mean([(lambda l, h: (l <= rho) & (rho <= h))(*fsc_interval(q, n)) for q in sig], 0)
print("殼層  係數數  母體ρ  平均FSC  標準差  1/√n·(1−ρ²)  區間涵蓋率")
for i in (3, 6, 9, 12): print(f"{i:3d} {n[i]:7d} {rho[i]:7.3f} {sig[:,i].mean():7.3f} {sig[:,i].std():8.4f} {(1-rho[i]**2)/np.sqrt(n[i]):10.4f} {cov[i]:9.3f}")
for name, m in masks.items(): print(f"{name}：體積比 {crude(m):.3f}，殼內公式 {ne[name][12]:.3f}，由標準差反推（第 12 殼）{1/(n[12]*sd[name][12]**2):.3f}，平均 FSC {mean[name][12]:+.4f}")
m = masks["半徑 6"]
value(cov=cov[3:15].mean(), nf6=ne["半徑 6"][12], cr6=crude(m), cr10=crude(masks["半徑 10"]), em6=1 / (n[12] * sd["半徑 6"][12] ** 2), nf10=ne["半徑 10"][12], em10=1 / (n[12] * sd["半徑 10"][12] ** 2),
      n12=n[12], sd12=sd["不遮"][12], th12=1 / np.sqrt(n[12]), sm12=sd["半徑 6"][12], m6=mean["半徑 6"][12], se6=sd["半徑 6"][12] / np.sqrt(reps))
