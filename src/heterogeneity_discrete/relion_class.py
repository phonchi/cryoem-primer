"""relion_refine 的三維分類，與固定姿態的 EM，讀同一批影像。"""
import re
from pathlib import Path
import numpy as np
from _lab import plt, save, show, value, BLUE, ORANGE, GRAY
from _spa import CENTERS, WIDTHS, AMPS, ctf, project, random_rotations, volume
from _relion import read_mrc, read_star, relion, workdir, write_mrc, write_star
from _fourier import disc, forward, ft2, power, solve

rng = np.random.default_rng(21); L, n, px = 32, 1200, 4.0
C = np.vstack([CENTERS, [[-2, 9, 5.]]]); W = np.r_[WIDTHS, 1.8]; amps = np.stack([np.r_[AMPS, 1.1], np.r_[AMPS, 0.]])   # 有／沒有配體
z = (rng.random(n) < .4).astype(int); R = random_rotations(n, rng); df = rng.uniform(1., 2.5, n); H = np.stack([ctf(L, u, px) for u in df])
X = np.stack([project(R[i:i + 1], L, None, C, W, amps[z[i]])[0] for i in range(n)]); X = np.real(np.fft.ifft2(np.fft.fft2(X) * H))
sg = np.sqrt(X.var() / .15); y = X + rng.normal(scale=sg, size=X.shape)

def em3d(y, H, R, V, s2, T=4., iters=12, flat=None):
    """姿態固定的 K 類三維 EM；每殼的先驗變異 τ² 取目前結構的功率譜。"""
    m = disc(L); Y = ft2(y) * m; H = np.fft.fftshift(H, axes=(1, 2)) * m; pi = np.full(len(V), 1 / len(V)); V = list(V)
    for _ in range(iters):
        d2 = np.stack([np.sum(np.abs(Y - H * forward(v, R)) ** 2, (1, 2)) for v in V], 1)
        g = np.log(pi) - d2 / (2 * s2); w = np.exp(g - g.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
        V = [solve(Y, H, w[:, k], R, flat or s2 / (T * np.maximum(power(V[k]), 1e-9)), x=V[k]) for k in range(len(V))]; pi = w.mean(0)
    return np.stack(V), w

m = disc(L); Hs = np.fft.fftshift(H, axes=(1, 2)) * m
sm = lambda e: np.real(np.fft.ifftn(np.fft.fftn(e) * np.exp(-sum(f ** 2 for f in np.meshgrid(*[np.fft.fftfreq(L)] * 3)) / .015)))
cons = sm(solve(ft2(y) * m, Hs, np.ones(n), R, lam=20.))                       # 低通後的共識圖
seeds = [cons + s * (lambda e: e * .1 * cons.std() / e.std())(sm(np.random.default_rng(1).normal(size=(L,) * 3))) for s in (1, -1)]
V, w = em3d(y, H, R, seeds, sg ** 2); lab = w.argmax(1)
_, wf = em3d(y, H, R, seeds, sg ** 2, flat=20.)                                 # 對照：每個頻率用同樣大小的懲罰

with workdir() as t:
    d = Path(t); s0 = y.std(); (d / "job").mkdir(); write_star(d, -y / s0, R, df, px)                 # RELION 的 CTF 正負號相反，先反轉對比
    for k in range(2): write_mrc(d / f"ref{k}.mrc", seeds[k] / s0, px)
    (d / "refs.star").write_text("data_\n\nloop_\n_rlnReferenceImage #1\nref0.mrc\nref1.mrc\n")
    relion(d, "relion_refine", "--i", "particles.star", "--ref", "refs.star", "--o", "job/run", "--K", 2, "--iter", 12, "--skip_align", "--ctf",
           "--tau2_fudge", 4, "--particle_diameter", 120, "--flatten_solvent", "--zero_mask", "--ini_high", 20, "--firstiter_cc", "--pad", 2, "--j", 2, "--random_seed", 1, "--dont_check_norm")
    st = read_star(d / "job" / "run_it012_data.star"); lr = st["ClassNumber"].astype(int) - 1; VR = [read_mrc(d / "job" / f"run_it012_class{k + 1:03d}.mrc") for k in range(2)]
    pr = st["MaxValueProbDistribution"].astype(float); version = re.search(r"version:?\s*([\d.]+)", relion(d, "relion_refine", "--version")).group(1)

# hide
acc = lambda l: max(np.mean(l == z), np.mean(l != z)); f1, f2 = acc(lab), acc(lr); ag = max(np.mean(lab == lr), np.mean(lab != lr))
b = np.stack([project(R[i:i + 1], L, None, C[-1:], W[-1:], np.array([1.1]))[0] for i in range(n)]); b = np.real(np.fft.ifft2(np.fft.fft2(b) * H)); base = X - (z == 0)[:, None, None] * b
orc = np.mean((np.sum((y - base) * b, (1, 2)) > np.sum(b * b, (1, 2)) / 2 + sg ** 2 * np.log(.4 / .6)) == (z == 0))
print(f"RELION {version}：正確率 {f2:.3f}，占比 {np.round(np.bincount(lr, minlength=2) / n, 3)}，平均最大機率 {pr.mean():.3f}"); print(f"自寫 EM：正確率 {f1:.3f}，占比 {np.round(w.mean(0), 3)}，平均最大機率 {w.max(1).mean():.3f}")
print(f"自寫 EM，懲罰不隨頻率改變：正確率 {acc(wf.argmax(1)):.3f}，平均最大機率 {wf.max(1).mean():.3f}"); value(flat=acc(wf.argmax(1)), pflat=wf.max(1).mean()); print(f"兩者指派相同的比例 {ag:.3f}；真占比 {1 - z.mean():.3f}／{z.mean():.3f}；已知真結構的上限 {orc:.3f}")
T = [volume(L, C, W, a) for a in amps]; sl = int(L // 2 + 5); D = [T[0] - T[1], V[0] - V[1], VR[0] - VR[1]]; D = [q * np.sign(np.vdot(q, D[0])) for q in D]; cor = [np.corrcoef(q.ravel(), D[0].ravel())[0, 1] for q in D]
fig, ax = plt.subplots(1, 5, figsize=(12, 2.7)); show(ax[0], y[0], "一張觀測影像"); show(ax[1], cons[sl], "共識圖（切面）")
for q, a, nm in zip(D, ax[2:], ("真差異", "自寫 EM 的差異", "relion_refine 的差異")): v = abs(q[sl]).max(); show(a, q[sl], nm, cmap="RdBu_r", vmin=-v, vmax=v)
save(fig, "relion_class"); print("差異圖與真差異的相關：", np.round(cor[1:], 3)); value(version=version, acc1=f1, acc2=f2, agree=ag, orc=orc, c1=cor[1], c2=cor[2], p1=float(w.mean(0).min()), p2=float(np.bincount(lr, minlength=2).min() / n), true=float(z.mean()))
