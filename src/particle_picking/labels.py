"""標記不完整時，precision、recall 與 F1 會偏到哪裡。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY
from _mic import match, micrograph, nms, prf, templates
from _ncc import MASK, fast_ncc

# hide
rng = np.random.default_rng(41); L, n = 512, 60; T = templates(10, rng); inside = lambda c: np.all((c >= 20) & (c < L - 20), 1); mics = []
for _ in range(10):
    a = rng.uniform(2.0, 4.5, n); y, xy = micrograph(L, n, rng, amp=a, junk=6); c, s = nms(fast_ncc(y, T, MASK)[0], .215, 22); k = inside(c); mics.append((c[k], s[k], xy, a))
def score(keep, tol=7):                                  # keep(a, rng) 決定哪些真粒子有標記
    r = []
    for c, s, xy, a in mics: lab = keep(a); r.append((match(c, xy[lab], tol).sum(), len(c), lab.sum()))
    tp, m, k = np.sum(r, 0); p, q = tp / m, tp / k; return p, q, 2 * p * q / (p + q)
full = score(lambda a: np.ones(n, bool)); fr = np.array([1, .9, .8, .7, .6, .5]); rnd = np.array([score(lambda a: rng.random(n) < f) for f in fr]); hard = np.array([score(lambda a: a >= np.quantile(a, 1 - f)) for f in fr])
print("標記比例   隨機漏標 P / R / F1        只漏掉較暗的粒子 P / R / F1"); [print(f"{f:6.1f}      {a[0]:.2f}  {a[1]:.2f}  {a[2]:.2f}             {b[0]:.2f}  {b[1]:.2f}  {b[2]:.2f}") for f, a, b in zip(fr, rnd, hard)]
tol = np.arange(1, 13); tl = np.array([score(lambda a: np.ones(n, bool), t) for t in tol])
fig, ax = plt.subplots(1, 3, figsize=(11, 3.3))
for a, r, ti in [(ax[0], rnd, "隨機漏標"), (ax[1], hard, "只漏掉較暗的粒子")]:
    for j, (nm, c) in enumerate([("precision", BLUE), ("recall", GREEN), ("F1", ORANGE)]): a.plot(fr, r[:, j], "o-", color=c, label=nm)
    a.plot(fr, full[0] * fr, ":", color=GRAY, label="$\\rho$ × 真實 precision"); a.set_ylim(.3, 1.02); a.invert_xaxis(); a.set_xlabel("有標記的比例"); a.set_title(ti)
ax[0].legend(fontsize=8.5, loc="lower left"); ax[2].plot(tol, tl[:, 0], "o-", color=BLUE, label="precision"); ax[2].plot(tol, tl[:, 1], "o-", color=GREEN, label="recall"); ax[2].set_xlabel("配對容差（像素）"); ax[2].set_title("容差決定分數"); ax[2].legend(fontsize=8.5); ax[2].set_ylim(0, 1.02)
save(fig, "labels"); value(P=full[0], R=full[1], F=full[2], rp7=rnd[3, 0], rr7=rnd[3, 1], rf7=rnd[3, 2], hp7=hard[3, 0], hr7=hard[3, 1], hf7=hard[3, 2], t2=tl[1, 1], t7=tl[6, 1])
