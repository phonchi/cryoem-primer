"""RELION 的初始模型（VDAM）：只給影像與 CTF，不給任何角度。"""
import re
from pathlib import Path
import numpy as np
from _relion import matrix, read_mrc, read_star, relion, workdir, write_star
from _spa import ctf, random_rotations, volume
from _ops import images, molecule, register
from _ab import fsc_aligned
from _lab import plt, save, show, value, BLUE, ORANGE

rng = np.random.default_rng(11)
L, n = 32, 400; mol = molecule(); V = volume(L, *mol); R = random_rotations(n, rng)
df = rng.uniform(.8, 2.2, n); H = np.stack([ctf(L, d) for d in df])
y = np.real(np.fft.ifft2(np.fft.fft2(images(R, L, mol)) * H)); s = np.sqrt(y.var() / .3)
y = -(y + rng.normal(scale=s, size=y.shape)) / s                         # RELION 的對比，背景雜訊標準差 1

with workdir() as t:
    d = Path(t); write_star(d, y, None, df); (d / "out").mkdir()
    relion(d, "relion_refine", "--i", "particles.star", "--o", "out/run", "--grad", "--denovo_3dref", "--iter", 25, "--K", 1, "--sym", "C1",
           "--ctf", "--flatten_solvent", "--zero_mask", "--particle_diameter", 90, "--tau2_fudge", 4, "--healpix_order", 2, "--oversampling", 0, "--grad_ini_subset", 60, "--grad_fin_subset", 120,
           "--offset_range", 0.5, "--offset_step", 1, "--pad", 1, "--grad_write_iter", 5, "--random_seed", 1, "--j", 2, "--dont_combine_weights_via_disc")
    its = sorted(int(re.search(r"it(\d+)", p.name).group(1)) for p in (d / "out").glob("*_class001.mrc"))
    maps = {i: read_mrc(d / f"out/run_it{i:03d}_class001.mrc") for i in its}
    star = read_star(d / f"out/run_it{its[-1]:03d}_data.star")

order = np.array([int(v.split("@")[0]) - 1 for v in star["ImageName"]])
Rhat = matrix(np.stack([star[k].astype(float) for k in ("AngleRot", "AngleTilt", "AnglePsi")], 1))
# hide
al, err, flip, Q = register(Rhat, R[order]); f = {i: fsc_aligned(m, V, Q, flip, 14) for i, m in maps.items()}
pick = its[:: max(1, (len(its) - 1) // 3)][:3] + [its[-1]]; pick = sorted(set(pick))
fig, ax = plt.subplots(1, len(pick) + 1, figsize=(2.5 * len(pick) + 3, 2.8), gridspec_kw={"width_ratios": [1] * len(pick) + [1.4]})
for a, i in zip(ax, pick): show(a, maps[i].sum(0), f"第 {i} 次迭代")
for i in pick: ax[-1].plot(range(1, 15), f[i], label=f"第 {i} 次", alpha=.4 + .6 * (i == pick[-1]))
ax[-1].set_ylim(-.3, 1.05); ax[-1].legend(fontsize=8); ax[-1].set_xlabel("頻率殼層"); ax[-1].set_title("和真值的 FSC（對齊後）")
save(fig, "relion_denovo")
print("迭代", its, "　角度誤差中位數 %.1f°" % err, "　鏡像：", flip); print("FSC 第 3、5、7 殼", np.round(f[its[-1]][[2, 4, 6]], 2).tolist())
value(err=err, f5=f[its[-1]][4], f3=f[its[-1]][2], f7=f[its[-1]][6], flip=int(flip))
