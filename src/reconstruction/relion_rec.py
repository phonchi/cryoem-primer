"""relion_reconstruct 與本章的 CG，讀同一批影像、同一組姿態。"""
import re
from pathlib import Path
import numpy as np
from _relion import read_mrc, relion, workdir, write_star
from _spa import ctf, random_rotations, volume
from _ops import disc, fsc, ft2, images, molecule, shell_filter, solve
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, GRAY

rng = np.random.default_rng(11)
L, n = 32, 1000; mol = molecule(); V = volume(L, *mol); R = random_rotations(n, rng)
df = rng.uniform(.8, 2.2, n); H = np.stack([ctf(L, d) for d in df])
y = np.real(np.fft.ifft2(np.fft.fft2(images(R, L, mol)) * H)); sigma = np.sqrt(y.var() / .5)
y = y + rng.normal(scale=sigma, size=y.shape)

with workdir() as t:
    d = Path(t); write_star(d, -y, R, df)                    # RELION 的 CTF 正負號和本站相反，影像要先反轉對比
    relion(d, "relion_reconstruct", "--i", "particles.star", "--o", "rec.mrc", "--ctf", "--pad", 2)
    U1 = read_mrc(d / "rec.mrc")
    version = re.search(r"version:?\s*([\d.]+)", relion(d, "relion_refine", "--version")).group(1)
U2 = solve(ft2(y), R, np.fft.fftshift(H, axes=(1, 2)), 1e-3 * L, iters=60)

r = np.sqrt(sum(a ** 2 for a in np.meshgrid(*[np.arange(L) - L // 2] * 3, indexing="ij")))
U3 = U2 * np.clip((L / 2 - r) / 3, 0, 1)                      # RELION 會把半徑 L/2 以外設為 0，這裡照做

# hide
T = shell_filter(V, np.ones(16)); fit = lambda U: np.vdot(U, U2) / np.vdot(U, U); s1 = fit(U1)
A1 = shell_filter(U1, np.ones(16)); f1, f2, f3, f12 = fsc(U1, V), fsc(U2, V), fsc(U3, V), fsc(U1, U3)
out = U1[r > L / 2 + 1].std() * s1 / U2[r > L / 2 + 1].std()
fig, ax = plt.subplots(1, 4, figsize=(11, 2.9), gridspec_kw={"width_ratios": [1, 1, 1, 1.5]})
for a, U, tt in zip(ax, (T, fit(A1) * A1, U3), ("真值", "relion_reconstruct", "本章的 CG 加遮罩")): show(a, U[16], tt, vmin=-.3 * T.max(), vmax=T.max())
x = np.arange(1, 16); ax[3].plot(x, f1[1:], color=ORANGE, label="RELION 與真值"); ax[3].plot(x, f2[1:], "--", color=BLUE, label="CG 與真值"); ax[3].plot(x, f3[1:], "--", color=GRAY, label="CG 加球形遮罩"); ax[3].plot(x, f12[1:], ":", color=GREEN, label="兩者之間")
ax[3].set_ylim(-.1, 1.05); ax[3].legend(fontsize=9); ax[3].set_xlabel("頻率殼層"); ax[3].set_title("FSC")
save(fig, "relion_rec")
print("RELION", version); print("殼　RELION-真值　CG-真值　CG 加遮罩-真值　RELION-CG 加遮罩")
for j in (3, 6, 9, 12, 14): print(f"{j:2d}　{f1[j]:8.3f}　{f2[j]:8.3f}　{f3[j]:8.3f}　　　{f12[j]:8.3f}")
value(version=version, f1=f1[9], f2=f2[9], f3=f3[9], out=out, f12=f12[9], f12m=f12[1:15].min(), scale=s1)
