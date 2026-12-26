"""低 SNR 時 common line 找得對的比例，以及用第三張影像投票。"""
import numpy as np
from _spa import random_rotations
from _ops import images, molecule, polar
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY

rng = np.random.default_rng(3)
L, n, nth = 32, 150, 72; mol = molecule(); R = random_rotations(n, rng); X = images(R, L, mol); kr = np.arange(1, 11.0)

def true_lines(R):
    """影像 i 裡，和影像 j 的共同線的角度：共同線是 q = νᵢ × νⱼ（i < j），看 Rᵢq 的方位角。"""
    nu = R[:, 2]; q = np.cross(nu[:, None], nu[None]) * np.sign(np.arange(n)[None] - np.arange(n)[:, None])[..., None]; c = np.einsum("iab,ijb->ija", R, q)
    return np.arctan2(c[..., 1], c[..., 0])

def detect(y):
    """每對影像找相關最高的線；cl[i, j] 是影像 i 裡的角度。"""
    P = polar(y, kr, nth).transpose(0, 2, 1); P = P / np.linalg.norm(P, axis=-1, keepdims=True); cl = np.zeros((n, n))
    for i in range(n - 1):
        C = np.einsum("ak,jbk->jab", P[i, : nth // 2], P[i + 1:].conj(), optimize=True).real
        a, b = np.unravel_index(C.reshape(len(C), -1).argmax(1), C.shape[1:])
        cl[i, i + 1:], cl[i + 1:, i] = 2 * np.pi * a / nth, 2 * np.pi * b / nth
    return cl

def vote(cl, i, j, bins=np.arange(0, 181, 5)):
    """用每個第三張影像 k 算出 νᵢ 與 νⱼ 的夾角，收成直方圖。"""
    k = np.setdiff1d(np.arange(n), (i, j))
    a, b, c = np.cos(cl[k, i] - cl[k, j]), np.cos(cl[i, k] - cl[i, j]), np.cos(cl[j, k] - cl[j, i])
    ok = 1 + 2 * a * b * c - a ** 2 - b ** 2 - c ** 2 > 1e-3                # 三個夾角要能組成三面角
    x = (a - b * c) / (np.sin(cl[i, k] - cl[i, j]) * np.sin(cl[j, k] - cl[j, i]) + 1e-9)   # 球面餘弦定理
    return np.degrees(np.arccos(np.clip(x[ok], -1, 1))), ok.mean()

# hide
tl = true_lines(R); iu = np.triu_indices(n, 1); wrap = lambda d: abs((d + np.pi) % (2 * np.pi) - np.pi)
def good(cl):
    d0 = np.maximum(wrap(cl - tl), wrap(cl.T - tl.T)); d1 = np.maximum(wrap(cl - tl + np.pi), wrap(cl.T - tl.T + np.pi)); return np.degrees(np.minimum(d0, d1))[iu] < 10
snrs = [8, 4, 2, 1, .5, .25, .12, .06, .03]; rate = []; cls = {}
for q in snrs: cls[q] = detect(X + rng.normal(scale=np.sqrt(X.var() / q), size=X.shape)); rate.append(good(cls[q]).mean())
chance = good(rng.uniform(0, 2 * np.pi, (n, n))).mean()
fig, ax = plt.subplots(1, 3, figsize=(11.4, 3.2)); ax[0].semilogx(snrs, rate, "o-", color=BLUE); ax[0].axhline(chance, color=GRAY, ls=":", label=f"隨便猜（{chance:.3f}）"); ax[0].set_xlabel("SNR"); ax[0].set_ylabel("誤差 10° 內的比例"); ax[0].legend(fontsize=9)
ang = lambda i, j: np.degrees(np.arccos(R[i, 2] @ R[j, 2])); G = np.zeros((n, n), bool); q0 = 2; cl = cls[q0]; G[iu] = good(cl)
peaks, right = [], []
for i in range(40):
    for j in range(i + 1, 40):
        h = np.histogram(vote(cl, i, j)[0], np.arange(0, 181, 5))[0]; peaks.append((h[:-1] + h[1:]).max()); right.append(G[i, j])
peaks, right = np.array(peaks), np.array(right); ids = [(i, j) for i in range(40) for j in range(i + 1, 40)]
pick = [ids[np.argsort(-peaks * right)[3]], next(p for p, r, k in zip(ids, right, peaks) if not r and 50 < ang(*p) < 130)]
for a, (i, j), tt in zip(ax[1:], pick, ("這一對的線找對了", "這一對的線找錯了")):
    v, _ = vote(cl, i, j); a.hist(v, np.arange(0, 181, 5), color=ORANGE, alpha=.8); a.axvline(ang(i, j), color=BLUE, ls="--", label="真的夾角"); a.set_title(tt); a.set_xlabel("投票得到的夾角（度）"); a.set_ylabel("票數"); a.legend(fontsize=9); a.set_ylim(0, 24)
top = np.argsort(-peaks)[: len(peaks) // 10]
save(fig, "clrate")
print("SNR　", snrs); print("比例　", np.round(rate, 2).tolist()); print(f"SNR {q0}：全部配對的正確率 {right.mean():.2f}，票數最集中的一成配對 {right[top].mean():.2f}")
value(chance=chance, base=right.mean(), top=right[top].mean(), **{f"r{str(q).replace('.', '_')}": r for q, r in zip(snrs, rate)})
