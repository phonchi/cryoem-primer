"""relion_refine 的二維分類（K = 1）與自寫 EM，讀同一批影像。"""
import numpy as np
from _lab import plt, save, show, value
from _spa import project, rot_z
from _em2d import best_match, em2d
from _relion import class2d

rng = np.random.default_rng(12); L, n = 32, 500
C = np.array([[-8, 0, 0], [-4, 0, 0], [0, 0, 0], [4, 1, 0], [7, 4, 0], [-6, 5, 0.0]]); W = np.array([2, 2, 2.4, 1.8, 1.8, 1.8]); A = np.ones(6)
proj = lambda a, s: project(rot_z(a), L, s, C, W, A)
truth = proj(0.0, np.zeros((1, 2)))[0]; sg = np.sqrt(truth.var() / 0.12); truth = truth / sg                  # 雜訊標準差調成 1
real = proj(rng.uniform(0, 2 * np.pi, n), rng.uniform(-2, 2, (n, 2))) / sg + rng.normal(size=(n, L, L))       # 有粒子
noise = rng.normal(size=(n, L, L))                                                                            # 純雜訊
g = np.hypot(*np.meshgrid(np.arange(L) - L // 2, np.arange(L) - L // 2)); blob = truth.max() * np.exp(-g ** 2 / 60)   # 模糊的初始參考

mine, p1, s1 = em2d(real, blob, 1.2, 10)
rel, p2, ver = class2d(real, blob)
mn, _, _ = em2d(noise, truth, 1.0, 10); mh, _, _ = em2d(noise, truth, 1.0, 10, hard=True)
rn, pn, _ = class2d(noise, truth); rf, pf, _ = class2d(noise, truth, zero_mask=False)     # 遮罩外補 0／補雜訊
# hide
mask = np.hypot(*np.meshgrid(np.arange(L) - L // 2, np.arange(L) - L // 2)) < 80 / 3 / 2; mm, pm, smm = em2d(noise * mask, truth, 1.0, 10); _, p0, _ = em2d(noise, truth, 1.0, 10)
cc = lambda a, b: best_match(a, b)[0]; al = lambda a: best_match(a, truth)[1]
print(f"RELION {ver}，{n} 張 {L}×{L} 影像"); print(f"有粒子：與真值的相關　自寫 EM {cc(mine[-1], truth):.3f}，relion_refine {cc(rel[-1], truth):.3f}；兩者互相 {cc(mine[-1], rel[-1]):.3f}"); print(f"最大事後機率的平均　自寫 {p1.mean():.2f}，relion_refine {p2.mean():.2f}；自寫的 σ 估計 {s1:.3f}")
nm = lambda a: np.linalg.norm(a - a.mean()) / np.linalg.norm(truth - truth.mean())
sc = lambda a: 0.0 if a.std() < 1e-9 else np.corrcoef(a.ravel(), truth.ravel())[0, 1]
for t, a in (("硬指派", mh), ("自寫 EM", mn), ("relion_refine", rn), ("relion_refine，遮罩外補雜訊", rf), ("自寫 EM，影像先套遮罩", mm)): print(f"純雜訊，{t}：第 1 輪 相關 {sc(a[1]):.2f} 範數比 {nm(a[1]):.2f}；第 10 輪 相關 {sc(a[-1]):.2f} 範數比 {nm(a[-1]):.2f}")
print(f"純雜訊第 10 輪的最大事後機率：自寫 {p0.mean():.2f}，套遮罩 {pm.mean():.2f}（σ 估計 {smm:.2f}），relion_refine {pn.mean():.2f}，遮罩外補雜訊 {pf.mean():.2f}"); value(rf=nm(rf[-1]), pf=pf.mean(), frac=mask.mean(), sf=np.sqrt(mask.mean()), mn=nm(mm[-1]), mc=sc(mm[-1]), ms=smm, mp=pm.mean(), pn=pn.mean(), p0=p0.mean())
fig, ax = plt.subplots(2, 5, figsize=(11, 4.6)); v = np.abs(truth).max(); kw = dict(vmin=-.15 * v, vmax=v)
for a, im, t in zip(ax[0], (truth, real[0], blob, al(mine[-1]), al(rel[-1])), ("真值", "一張影像（有粒子）", "初始參考", "自寫 EM，10 輪", "relion_refine，10 輪")): show(a, im, t, **({} if a is ax[0][1] else kw))
for a, im, t in zip(ax[1], (truth, noise[0], mh[-1], mn[-1], rn[-1]), ("初始參考＝真值", "一張影像（純雜訊）", "硬指派，10 輪", "自寫 EM，10 輪", "relion_refine，10 輪")): show(a, im, t, **({} if a is ax[1][1] else kw))
save(fig, "relion_em"); value(version=ver, c1=cc(mine[-1], truth), c2=cc(rel[-1], truth), c12=cc(mine[-1], rel[-1]), p1=p1.mean(), p2=p2.mean(), hn1=nm(mh[1]), hn=nm(mh[-1]), hc=sc(mh[-1]), en1=nm(mn[1]), en=nm(mn[-1]), ec=sc(mn[-1]), rn1=nm(rn[1]), rn=nm(rn[-1]), rc=sc(rn[-1]))
# show
