"""偏好取向與方向性 FSC。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, RED, GRAY
from _fsc import molecule, envelope, noise_with, shells, fsc, crossing

def cone_fsc(FA, FB, u, half_angle, s):
    """只用方向 u 周圍圓錐（含對頂）內的係數。"""
    L = FA.shape[0]; f = np.fft.fftfreq(L) * L; Z, Y, X = np.meshgrid(f, f, f, indexing="ij")
    c = abs(X * u[0] + Y * u[1] + Z * u[2]) / np.maximum(np.sqrt(X * X + Y * Y + Z * Z), 1e-9)
    w = c >= np.cos(np.deg2rad(half_angle))
    return fsc(FA * w, FB * w, s)

# hide
rng = np.random.default_rng(9); L, pix = 64, 1.5; s = shells(L); V, _ = molecule(L, 500, rad=.27); FS = np.fft.fftn(V) * envelope(L, 70)
f = np.fft.fftfreq(L) * L; Z, Y, X = np.meshgrid(f, f, f, indexing="ij"); r = np.sqrt(X * X + Y * Y + Z * Z); cz = abs(Z) / np.maximum(r, 1e-9)
def views(kind, n=20000):
    v = rng.normal(size=(n, 3))
    if kind == "偏好": v = np.concatenate([np.array([0, 0, 1.]) + .35 * v[: int(.95 * n)], v[int(.95 * n):]])
    return v / np.linalg.norm(v, axis=1, keepdims=True)
g = np.linspace(0, 1, 60)
def coverage(v, d=.04):
    """方向與 z 軸夾角餘弦為 g 時，切面通過該方向的影像比例，以均勻分布為 1。"""
    u = np.stack([np.sqrt(1 - g ** 2), 0 * g, g]); return np.mean(abs(v @ u) < d, 0) / d
res = {}; k = np.arange(L // 2) / (L * pix); fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.5)); ang = np.array([0, 15, 30, 45, 60, 75, 90])
for kind, c in (("均勻", GRAY), ("偏好", BLUE)):
    cov = coverage(views(kind)); w = np.interp(cz, g, cov); ax[0].plot(np.rad2deg(np.arccos(g)), cov, color=c, label=kind)
    P = 420.0 / np.maximum(w, .02) ; FA, FB = (FS + np.fft.fftn(noise_with(P * 1.0, rng)) for _ in range(2)); tot = fsc(FA, FB, s)
    cs = [cone_fsc(FA, FB, (np.sin(np.deg2rad(a)), 0, np.cos(np.deg2rad(a))), 20, s) for a in ang]; d = [L * pix / crossing(q, .143) for q in cs]
    scf = 1 / np.mean(np.interp(rng.random(20000), g, 1 / np.maximum(cov, .02))); res[kind] = (L * pix / crossing(tot, .143), d, scf)
    ax[2].plot(ang, d, "o-", color=c, label=f"{kind}取向"); ax[2].axhline(res[kind][0], color=c, ls=":")
    if kind == "偏好": ax[1].plot(k, tot, color="k", label="全部方向"); ax[1].plot(k, cs[0], color=RED, label="沿 z 的圓錐"); ax[1].plot(k, cs[-1], color=GREEN, label="沿 x 的圓錐"); ax[1].axhline(.143, color=GRAY, ls=":")
ax[0].set_xlabel("與 z 軸的夾角（度）"); ax[0].set_title("相對取樣密度"); ax[0].legend(); ax[1].set_xlabel("空間頻率（1/Å）"); ax[1].set_title("偏好取向的 FSC"); ax[1].legend(fontsize=9)
ax[2].set_xlabel("圓錐方向與 z 軸的夾角（度）"); ax[2].set_title("0.143 解析度（Å）；虛線為整體"); ax[2].invert_yaxis(); ax[2].legend(fontsize=9)
save(fig, "directional")
for n, (t, d, q) in res.items(): print(f"{n}取向：整體 {t:.2f} Å；各方向（與 z 夾 0…90 度）{np.round(d,2)}；取樣補償因子 {q:.2f}")
value(gu=res["均勻"][0], gp=res["偏好"][0], z=res["偏好"][1][0], x=res["偏好"][1][-1], scf=res["偏好"][2], scfu=res["均勻"][2])
