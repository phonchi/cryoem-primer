"""RELION 的 3D auto-refine：兩半獨立，從低解析度參考開始。"""
import re
from pathlib import Path
import numpy as np
from _relion import matrix, read_mrc, read_star, relion, workdir, write_mrc, write_star
from _spa import ctf, random_rotations, volume
from _ops import angle, fsc, images, molecule, register, shell_filter
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, GRAY

rng = np.random.default_rng(12)
L, n = 32, 600; mol = molecule(); V = volume(L, *mol); R = random_rotations(n, rng)
df = rng.uniform(.8, 2.2, n); H = np.stack([ctf(L, d) for d in df])
y = np.real(np.fft.ifft2(np.fft.fft2(images(R, L, mol)) * H)); s = np.sqrt(y.var() / .5)
y = -(y + rng.normal(scale=s, size=y.shape)) / s                         # RELION 的對比，背景雜訊標準差 1

with workdir() as t:
    d = Path(t); write_star(d, y, None, df); (d / "out").mkdir()
    write_mrc(d / "ref.mrc", shell_filter(V, (np.arange(16) <= 3) * 1.0) / s, 3.0)
    log = relion(d, "relion_refine_mpi", "--i", "particles.star", "--ref", "ref.mrc", "--o", "out/run", "--auto_refine", "--split_random_halves",
                 "--firstiter_cc", "--ini_high", 30, "--ctf", "--particle_diameter", 90, "--flatten_solvent", "--zero_mask", "--sym", "C1",
                 "--healpix_order", 2, "--auto_local_healpix_order", 3, "--oversampling", 1, "--offset_range", 0.5, "--offset_step", 1,
                 "--low_resol_join_halves", 40, "--pad", 2, "--random_seed", 1, "--j", 1, mpi=3)
    rows = []
    for p in sorted((d / "out").glob("run_it*_half1_model.star")):
        i = int(re.search(r"it(\d+)", p.name).group(1)); part = read_star(p.with_name(f"run_it{i:03d}_data.star")); m = read_star(p, "model_class_1")
        o = np.array([int(v.split("@")[0]) - 1 for v in part["ImageName"]]); E = matrix(np.stack([part[k].astype(float) for k in ("AngleRot", "AngleTilt", "AnglePsi")], 1))
        samp = (d / f"out/run_it{i:03d}_sampling.star").read_text(); order = int(re.search(r"_rlnHealpixOrder +(\d+)", samp).group(1))
        rows.append((i, 60 / 2 ** order, np.median(angle(register(E, R[o])[0], R[o])) if i else np.nan, m["GoldStandardFsc"].astype(float)))
    final, halves = read_mrc(d / "out/run_class001.mrc"), [read_mrc(d / f"out/run_half{h}_class001_unfil.mrc") for h in (1, 2)]

# hide
cut = lambda f: next((j for j in range(1, len(f)) if f[j] < .143), len(f)) ; F, Ft = fsc(*halves), fsc(final, V)
fig, ax = plt.subplots(1, 4, figsize=(11.6, 2.9), gridspec_kw={"width_ratios": [1, 1, 1.4, 1.4]}); T = shell_filter(V, np.ones(16)); show(ax[0], T[16], "真值", vmin=-.1 * T.max(), vmax=T[16].max()); show(ax[1], final[16], "RELION 的最後結果", vmin=-.1 * final.max(), vmax=final[16].max())
ax[2].plot([r[0] for r in rows[1:]], [r[2] for r in rows[1:]], "o-", color=ORANGE, label="角度誤差中位數"); ax[2].plot([r[0] for r in rows[1:]], [r[1] / 2 for r in rows[1:]], ":", color=GRAY, label="格點間隔（過取樣後）"); ax[2].set_yscale("log"); ax[2].set_yticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"]); ax[2].minorticks_off(); ax[2].set_xlabel("迭代"); ax[2].set_ylabel("度"); ax[2].legend(fontsize=8.5)
ax[3].plot(range(1, 16), F[1:], color=BLUE, label="兩張半圖"); ax[3].plot(range(1, 16), np.clip(Ft[1:], 0, 1) ** 2, "--", color=GREEN, label="最後結果與真值的 FSC²"); ax[3].axhline(.143, color=GRAY, lw=.8); ax[3].legend(fontsize=8.5); ax[3].set_xlabel("頻率殼層"); ax[3].set_ylim(-.1, 1.05)
save(fig, "relion_refine")
print("RELION", re.search(r"version:?\s*([\d.]+)", relion(".", "relion_refine", "--version")).group(1)); print("迭代　格點間隔（度）　角度誤差（度）　FSC 0.143 的殼")
for i, st, e, f in rows[1:]: print(f"{i:3d}　　{st:6.2f}　　　　　{e:5.1f}　　　　　{cut(f)}")
value(first=rows[1][2], last=rows[-1][2], nit=rows[-1][0], step=rows[-1][1], cut=cut(F), true=cut(np.clip(Ft, 0, 1) ** 2 / (2 - np.clip(Ft, 0, 1) ** 2)))
