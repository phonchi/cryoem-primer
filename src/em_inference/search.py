"""同一張影像的姿態搜尋：窮舉、兩階段與分支界限要算多少。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY
from _spa import project, rot_z

L, sigma_snr = 48, 0.05
ang = np.arange(0, 360, 2.0); sh = np.arange(-4, 4.01, 0.5)                      # 細網格：180 個角度 × 17 × 17 個位移
f = np.fft.fftfreq(L); KX, KY = np.meshgrid(f, f); half = (KY > 0) | ((KY == 0) & (KX > 0)); rad = np.hypot(KX, KY)[half] * L
o = np.argsort(rad, kind="stable"); rad = rad[o]; kx, ky = KX[half][o], KY[half][o]
ft = lambda x: np.fft.fft2(x, norm="ortho")[..., half][..., o]                     # 只留一半頻率，由低頻排到高頻
S = ft(project(rot_z(np.radians(ang)), L)); X0 = project(rot_z(0.0), L); sg = np.sqrt(X0.var() / sigma_snr); S = S / sg * np.sqrt(2)
SY, SX = [a.ravel() for a in np.meshgrid(sh, sh, indexing="ij")]; phase = np.exp(-2j * np.pi * (np.outer(SX, kx) + np.outer(SY, ky)))
P = (np.abs(S) ** 2)

def cost(y, a, t, lo=0, hi=None):
    """½‖y - s‖² 在頻率編號 lo:hi 的部分；a、t 是候選的角度與位移編號。"""
    return 0.5 * np.array([np.sum(np.abs(y[lo:hi] - S[i, lo:hi] * phase[j, lo:hi]) ** 2) for i, j in zip(a, t)]) if len(a) < 200 else \
        0.5 * ((np.abs(y[lo:hi]) ** 2).sum() + P[a, lo:hi].sum(1)) - np.real((np.conj(S[:, lo:hi]) * y[lo:hi]) @ np.conj(phase[:, lo:hi]).T)[a, t]

def branch_and_bound(y, radii=(4, 6, 8, 11, 15, 24)):
    """先用低頻算成本，再用高頻能量給出下界，刪掉不可能的候選。"""
    A, T = [q.ravel() for q in np.meshgrid(np.arange(len(ang)), np.arange(len(SX)), indexing="ij")]; work, left = 0, [len(A)]
    for r in radii:
        m = np.searchsorted(rad, r, side="right"); low = cost(y, A, T, 0, m); work += len(A) * m
        hi = P[:, m:].sum(1).max(); const = 0.5 * (np.abs(y[m:]) ** 2).sum()
        bound = low + const - 0.5 * hi - 4 * np.sqrt(hi)                          # 4 個標準差的雜訊餘裕
        b = low.argmin(); best = cost(y, A[[b]], T[[b]])[0]; work += len(kx)      # 目前最好候選的真正成本
        keep = bound <= best; A, T = A[keep], T[keep]; left.append(len(A))
        if len(A) <= 1: break
    c = cost(y, A, T); j = c.argmin(); return (A[j], T[j]), work, left

def two_stage(y, frac=0.999):
    """粗網格（角度 4°、位移 1）算權重，保留 99.9% 的機率，再到細網格。"""
    ia, it = np.arange(0, len(ang), 2), np.where((SX % 1 == 0) & (SY % 1 == 0))[0]
    A, T = [q.ravel() for q in np.meshgrid(ia, it, indexing="ij")]; c = cost(y, A, T); w = np.exp(c.min() - c); w /= w.sum()
    q = np.argsort(-w); q = q[:np.searchsorted(np.cumsum(w[q]), frac) + 1]; fine = set()
    for i, t in zip(A[q], T[q]):
        for da in (0, 1):
            for dy in (0, 1):
                for dx in (0, 1):
                    yy, xx = divmod(t, len(sh)); yy, xx = min(yy + dy, len(sh) - 1), min(xx + dx, len(sh) - 1); fine.add(((i + da) % len(ang), yy * len(sh) + xx))
    F = np.array(sorted(fine)); c2 = cost(y, F[:, 0], F[:, 1]); return F, c2, (len(A) + len(F)) * len(kx), len(q) / len(A)
# hide
rng = np.random.default_rng(9); full = len(ang) * len(SX) * len(kx); AA, TT = [q.ravel() for q in np.meshgrid(np.arange(len(ang)), np.arange(len(SX)), indexing="ij")]; R = []; path = []
for _ in range(25):
    a, t = rng.integers(len(ang)), rng.integers(len(SX)); y = S[a] * phase[t] + rng.normal(size=len(kx)) + 1j * rng.normal(size=len(kx))
    c = cost(y, AA, TT); w = np.exp(c.min() - c); w /= w.sum(); b = c.argmin()
    (ba, bt), wk, left = branch_and_bound(y); F, c2, wk2, fr = two_stage(y); mass = w.reshape(len(ang), -1)[F[:, 0], F[:, 1]].sum()
    R.append([(ba == AA[b]) and (bt == TT[b]), wk / full, mass, wk2 / full, fr]); path.append(left + [left[-1]] * (7 - len(left)))
R = np.array(R, float); path = np.array(path) / len(AA); print(f"窮舉：{len(AA):,} 個姿態 × {len(kx):,} 個頻率")
print(f"分支界限：{R[:, 0].mean():.0%} 找到和窮舉相同的最佳姿態，計算量是窮舉的 {np.median(R[:, 1]):.1%}（中位數）")
print(f"兩階段：保留粗網格的 {np.median(R[:, 4]):.1%}，涵蓋細網格後驗機率的 {R[:, 2].mean():.1%}（最差 {R[:, 2].min():.1%}），計算量 {np.median(R[:, 3]):.1%}")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2)); ax[0].semilogy([0, 4, 6, 8, 11, 15, 24], path.T, color=BLUE, alpha=.35, lw=1.1); ax[0].set_xlabel("已使用的頻率半徑"); ax[0].set_ylabel("剩下的候選比例"); ax[0].set_title("分支界限：25 張影像")
C = c.reshape(len(ang), -1).min(1); ax[1].plot(ang, C - C.min(), color=GRAY, lw=1.2, label="完整成本")
m = np.searchsorted(rad, 6, side="right"); lo = cost(y, AA, TT, 0, m).reshape(len(ang), -1).min(1); hi = P[:, m:].sum(1).max(); bd = lo + .5 * (np.abs(y[m:]) ** 2).sum() - .5 * hi - 4 * np.sqrt(hi)
ax[1].plot(ang, bd - C.min(), color=ORANGE, label="只用半徑 6 以內算出的下界"); ax[1].axhline(0, color="k", lw=.8); ax[1].set_xlabel("平面內角度（度）"); ax[1].set_ylabel("½‖y − s‖² − 最小值"); ax[1].set_ylim(-6, 26); ax[1].legend(fontsize=9, loc="upper left"); save(fig, "search")
value(npose=len(AA), nk=len(kx), bb_ok=R[:, 0].mean(), bb=np.median(R[:, 1]), ts=np.median(R[:, 3]), ts_mass=R[:, 2].mean(), ts_min=R[:, 2].min(), ts_frac=np.median(R[:, 4]))
# show
