"""同一部影片交給 RELION 的位移校正，和自寫版比軌跡。"""
import tempfile
from pathlib import Path
import mrcfile
import numpy as np
from scipy.ndimage import map_coordinates
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY
from _align import align
from _movie import fshift, specimen
from _relion import read_star, relion, version

def run_motioncorr(movie, px, dose, patch, folder):
    """把影片寫成 MRC 堆疊與 STAR 檔，呼叫 RELION 自己的位移校正。"""
    d = Path(folder); (d / "Movies").mkdir(exist_ok=True)
    mrcfile.write(d / "Movies/m1.mrcs", movie.astype(np.float32), voxel_size=px, overwrite=True)
    (d / "movies.star").write_text(
        "data_optics\n\nloop_\n_rlnOpticsGroupName\n_rlnOpticsGroup\n_rlnMicrographOriginalPixelSize\n_rlnVoltage\n"
        f"_rlnSphericalAberration\n_rlnAmplitudeContrast\nopticsGroup1 1 {px} 300 2.7 0.1\n\n"
        "data_movies\n\nloop_\n_rlnMicrographMovieName\n_rlnOpticsGroup\nMovies/m1.mrcs 1\n")
    relion("relion_run_motioncorr", "--i", "movies.star", "--o", "MC", "--use_own", "--j", 2, "--bfactor", 150,
           "--patch_x", patch, "--patch_y", patch, "--dose_weighting", "--dose_per_frame", dose, "--save_noDW", "--skip_logfile", cwd=d)
    s = read_star(d / "MC/Movies/m1.star")
    g = np.array([s["global_shift"]["rlnMicrographShiftX"], s["global_shift"]["rlnMicrographShiftY"]], float).T
    c = np.array(s.get("local_motion_model", {}).get("rlnMotionModelCoeff", []), float).reshape(2, -1)      # x、y 各 18 個係數
    return g, mrcfile.read(d / "MC/Movies/m1_noDW.mrc").squeeze(), c

def poly_basis(u, v, t):
    """MotionCor2 的局部位移模型：空間二次 × 時間三次，共 18 項；t = 0 時為 0。"""
    s = np.stack([np.ones_like(u), u, u * u, v, v * v, u * v], -1)
    q = np.stack([t, t ** 2, t ** 3], -1)
    return (s[..., :, None] * q[..., None, :]).reshape(*np.shape(u), 18)

# hide
rng = np.random.default_rng(12)
L, T, px = 640, 12, 2.0
clean, _ = specimen(L, 90, rng, pixel=px)
tt = np.arange(T); g = 1 - np.exp(-tt / 3.0)
glob = np.c_[8 * g, -5 * g]
yy, xx = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
loc = lambda x, y: (12 * (x / L - .5) * (1 - 0.8 * (y / L - .5)), 10 * (y / L - .5) + 6 * (x / L - .5) ** 2)   # 冰層拱起造成的局部位移
lx, ly = loc(xx, yy)
warped = np.stack([map_coordinates(clean, [yy - glob[i, 1] - g[i] * ly, xx - glob[i, 0] - g[i] * lx], order=3, mode="wrap") for i in range(T)])
expose = lambda dose: rng.poisson(dose * px ** 2 * np.clip(1 + 0.10 * warped, 0, None)).astype(np.float32)
f = np.fft.fftfreq(L, px); R = np.hypot(f[None], f[:, None]); bins = np.arange(0.01, 0.25, 0.012); mid = (bins[1:] + bins[:-1]) / 2
taper = np.outer(*[np.clip(np.minimum(np.arange(L), L - 1 - np.arange(L)) / 60, 0, 1)] * 2)
Fc = np.fft.fft2(clean * taper)
def frc(im):                                             # 和無雜訊影像的環狀相關；先扣掉不可識別的整體位移
    F = np.fft.fft2((im - im.mean()) * taper); c = np.real(np.fft.ifft2(Fc.conj() * F * (R < 0.08)))
    p = np.unravel_index(np.argmax(c), c.shape); s = [(q + L // 2) % L - L // 2 for q in p]
    F = np.fft.fft2(fshift(im - im.mean(), (-s[1], -s[0])) * taper)
    return np.array([np.real(np.vdot(Fc[m], F[m])) / np.linalg.norm(Fc[m]) / np.linalg.norm(F[m]) for m in [(R >= a) & (R < b) for a, b in zip(bins[:-1], bins[1:])]])

def local_fit(mov, x, n):                                # 自寫版：每塊各自對齊，再用 18 項多項式擬合
    m = np.stack([fshift(a - a.mean(), -s) for a, s in zip(mov, x)]); w = L // n; U, S = [], []
    for i in range(n):
        for j in range(n):
            s, _ = align(m[:, i * w:(i + 1) * w, j * w:(j + 1) * w], r=8)
            U.append([(j + .5) / n - .5, (i + .5) / n - .5]); S.append(s)
    U, S = np.array(U), np.array(S); B = poly_basis(np.repeat(U[:, :1], T, 1), np.repeat(U[:, 1:], T, 1), np.repeat(tt[None] / T, len(U), 0))
    C = np.linalg.lstsq(B.reshape(-1, 18), S.reshape(-1, 2), rcond=None)[0]
    P = [poly_basis(xx / L - .5, yy / L - .5, np.full((L, L), i / T)) @ C for i in range(T)]
    cubic, linear = [sum(map_coordinates(a, [yy + p[..., 1], xx + p[..., 0]], order=o, mode="nearest") for a, p in zip(m, P)) for o in (3, 1)]
    return cubic, linear, np.sqrt(np.mean((B @ C - S) ** 2)), P

curves = {}
with tempfile.TemporaryDirectory() as d:
    ver, mov = version(d), expose(4.0)
    G, full, _ = run_motioncorr(mov, px, 4.0, 1, d)
    G4, loc4, C4 = run_motioncorr(mov, px, 4.0, 4, d)
mine, mysum = align(mov); myloc, mylin, fit, P = local_fit(mov, mine, 4)
print("RELION", ver)
true = lambda i: np.stack([glob[i, 0] + g[i] * lx, glob[i, 1] + g[i] * ly], -1)
e = lambda est: np.sqrt(np.mean([np.sum((est(i) - true(i) - (est(0) - true(0))) ** 2, -1).mean() for i in range(T)]))
d_g = np.sqrt(np.mean(np.sum((G + mine) ** 2, 1)))      # RELION 記的是「要加上去的修正」，正負號和 x 相反
print(f"整體位移：RELION 與自寫版相差 {d_g:.2f} 像素（均方根）")
eg, el = e(lambda i: np.broadcast_to(mine[i], (L, L, 2))), e(lambda i: mine[i] + P[i])
print(f"逐像素位移誤差（像素）：只校正整體 {eg:.2f}，加上局部多項式 {el:.2f}")
im = {"直接相加": (mov.sum(0), GRAY, "-"), "整體，自寫": (mysum, BLUE, "--"), "整體，RELION": (full, BLUE, "-"),
      "整體＋局部，自寫": (myloc, ORANGE, "--"), "整體＋局部，RELION": (loc4, ORANGE, "-")}
fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
ax[0].plot(*glob.T, "o-", color=GRAY, ms=4, label="整體位移的真值"); ax[0].plot(*mine.T, "s--", color=BLUE, ms=4, label="自寫"); ax[0].plot(*-G.T, "^-", color=GREEN, ms=4, label="RELION（反號）")
ax[0].invert_yaxis(); ax[0].set_xlabel("x（像素）"); ax[0].set_ylabel("y（像素）"); ax[0].legend(fontsize=8); ax[0].set_title("整體軌跡")
k = np.arange(40, L, 80); q = np.ix_(k, k)
D = true(T - 1) - true(0) - (glob[-1] - glob[0]); E = P[-1] + mine[-1] - (glob[-1] - glob[0])
ax[1].quiver(xx[q], yy[q], D[q][..., 0], D[q][..., 1], angles="xy", scale=0.12, scale_units="xy", color=GRAY, width=.008); ax[1].quiver(xx[q], yy[q], E[q][..., 0], E[q][..., 1], angles="xy", scale=0.12, scale_units="xy", color=ORANGE, width=.004)
ax[1].set_aspect("equal"); ax[1].invert_yaxis(); ax[1].set_xticks([]); ax[1].set_yticks([]); ax[1].set_title("最後一個影格的局部位移：真值（灰）與估計（橘）", fontsize=10)
for n, (a, c, ls) in im.items():
    r = frc(a); curves[n] = r; ax[2].plot(mid, r, ls, color=c, label=n, lw=1.8)
ax[2].set_xlabel("空間頻率（1/Å）"); ax[2].set_title("與無雜訊影像的相關"); ax[2].legend(fontsize=7.5); ax[2].set_ylim(-.05, 1)
save(fig, "relion_motion")
hi = (mid > .1) & (mid < .2)
for n, r in curves.items(): print(f"{n:<14s} 5–10 Å 的平均相關 {r[hi].mean():.2f}")
c = [float(r[hi].mean()) for r in curves.values()]
RL = [poly_basis(xx / L - .5, yy / L - .5, np.full((L, L), float(i))) @ C4.T for i in range(T)]
er = e(lambda i: -(G4[i] + RL[i])); print(f"RELION 局部模型的逐像素位移誤差（像素）：{er:.2f}")
lin = float(frc(mylin)[hi].mean()); print(f"整體＋局部，自寫但改用雙線性內插：{lin:.2f}")
value(lin=lin, er=er, ver=ver, dg=d_g, eg=eg, el=el, raw=c[0], gm=c[1], gr=c[2], lm=c[3], lr=c[4])
