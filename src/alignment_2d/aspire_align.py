"""同一批影像，自寫的對齊、ASPIRE 的兩種對齊器與 EMAN2 的 e2simmx.py。"""
import logging, subprocess, tempfile
import mrcfile
import numpy as np
from aspire.basis import FFBBasis2D
from aspire.classification import BFSRAverager2D, BFTAverager2D
from aspire.image import Image
from aspire.source import ArrayImageSource
from _al import PART, align, ang_err, shift_grid
from _lab import plt, save, value, BLUE, ORANGE, GREEN, PURPLE
from _spa import project, random_rotations, rot_z, add_noise

logging.disable(logging.CRITICAL)
def aspire_align(Averager, Y, a, rmax, **kw):
    """第 0 張放參考影像，其餘影像都和它對齊。"""
    src = ArrayImageSource(Image(np.concatenate([a[None], Y]).astype(np.float32)), pixel_size=1.0)
    basis = FFBBasis2D(a.shape[0], dtype=np.float32)
    n = len(Y) + 1
    rot, sh, _ = Averager(basis, src, radius=rmax, n_angles=180, **kw).align(np.arange(n)[None], np.zeros((1, n), bool))
    return rot[0, 1:], sh[0, 1:]

def eman_align(aligner, Y, a):
    """e2simmx.py：--saveali 會連同位移與角度一起存。參考放兩份，避開轉檔時寬度 1 的問題。"""
    with tempfile.TemporaryDirectory() as d:
        run = lambda *c: subprocess.run(c, cwd=d, check=True, capture_output=True)
        mrcfile.write(f"{d}/ref.mrcs", np.stack([a, a]).astype(np.float32)); mrcfile.write(f"{d}/img.mrcs", Y.astype(np.float32))
        run("e2simmx.py", "ref.mrcs", "img.mrcs", "sim.hdf", f"--align={aligner}", "--aligncmp=ccc",
            "--ralign=refine", "--raligncmp=ccc", "--cmp=ccc", "--saveali")
        run("e2proc2d.py", "sim.hdf", "sim.mrc")
        _, tx, ty, alpha, flip, _ = mrcfile.read(f"{d}/sim.mrc")[:, :, 0]
    psi = np.deg2rad(alpha); c, s = np.cos(psi), np.sin(psi)                 # EMAN2 回報的是「擺正」的變換：先轉再移
    return psi, -np.stack([c * tx - s * ty, s * tx + c * ty], 1)             # 換回本章的慣例：t = −R_ψ t'

# hide
import aspire
rng = np.random.default_rng(12); L, n = 48, 200; S = shift_grid(3); R0 = random_rotations(1, np.random.default_rng(3)); a = project(R0, L, **PART)[0]
psi = rng.uniform(0, 2 * np.pi, n); t = S[rng.integers(0, len(S), n)]; X = project(rot_z(psi) @ np.repeat(R0, n, 0), L, t, **PART)
methods = {"自寫（極座標）": lambda Y: align(Y, a, S, 180)[:2], "ASPIRE BFT": lambda Y: aspire_align(BFTAverager2D, Y, a, 3), "ASPIRE BFSR": lambda Y: aspire_align(BFSRAverager2D, Y, a, 3),
           "EMAN2 rotate_translate": lambda Y: eman_align("rotate_translate:maxshift=4", Y, a)}
snrs = [.4, .1, .05, .025]; out = {k: [] for k in methods}; err = {k: [] for k in methods}
ver = subprocess.run(["e2version.py"], capture_output=True, text=True).stdout.split("(")[0].strip()
print(f"ASPIRE {aspire.__version__}，{ver}；{n} 張 {L}×{L} 影像，位移半徑 3 像素")
print("每格：角度與位移都對的比例／這些影像的角度誤差均方根\n" + " " * 25 + "".join(f"SNR {s:<10}" for s in snrs))
Ys = [add_noise(X, s, rng)[0] for s in snrs]
for k, f in methods.items():
    row = ""
    for Y in Ys:
        p, u = f(Y); e = ang_err(p, psi); g = (e < 20) & (np.hypot(*(u - t).T) < 2.5); out[k].append(g.mean()); err[k].append(np.sqrt(np.mean(e[g] ** 2))); row += f"{out[k][-1]:.2f} / {err[k][-1]:.1f}°   "
    print(f"{k:<24} " + row)
fig, ax = plt.subplots(figsize=(7.4, 3.2)); x = np.arange(len(snrs))
for j, ((k, v), c) in enumerate(zip(out.items(), (BLUE, ORANGE, GREEN, PURPLE))): ax.bar(x + (j - 1.5) * .21, v, .19, color=c, label=k); value(**{f"m{j}_{i}": q for i, q in enumerate(v)}, **{f"e{j}_{i}": q for i, q in enumerate(err[k])})
ax.set_xticks(x, [f"SNR {s}" for s in snrs]); ax.set_ylabel("對齊正確的比例"); ax.set_ylim(0, 1.4); ax.legend(fontsize=8.5, ncol=2, loc="upper center"); save(fig, "aspire_align")
