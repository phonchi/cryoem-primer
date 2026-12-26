"""流程圖的小圖：同一個模擬分子，從影片一路走到原子模型。"""
import numpy as np
from _lab import DIR, plt, value
from _spa import add_noise, apply_ctf, ctf, project, random_rotations, rot_z

def molecule(arm=0.0, L=88, step=150):
    """主鏈：一段繞成環的螺旋，加上一支可以轉動的手臂。回傳 (點數, 3) 的座標，單位是像素。"""
    t = np.linspace(0, 1, step); a = 2 * np.pi * .86 * t; r = 15 + 3.5 * np.cos(2 * np.pi * 19 * t)
    body = np.stack([r * np.cos(a), r * np.sin(a) * .85, 6 * np.sin(2 * a) + 3.5 * np.sin(2 * np.pi * 19 * t)], 1)
    s = np.linspace(0, 1, step // 3); w = 2 * np.pi * 7 * s; rod = np.stack([6 + 20 * s, 3.4 * np.cos(w), 3.4 * np.sin(w)], 1)
    c, d = np.cos(arm), np.sin(arm); rod = rod @ np.array([[c, d, 0], [-d, c, 0], [0, 0, 1.0]])
    return np.concatenate([body, body[-1] + rod - rod[0] + [0, 0, 1]]) - [4, -1, 0]

def density(x, width, L=88):
    """各點放一顆高斯球，逐點累加。"""
    g = np.arange(L) - L // 2; V = np.zeros((L, L, L))
    for p in x:
        e = [np.exp(-(g - q) ** 2 / (2 * width ** 2)) for q in p]; V += e[2][:, None, None] * e[1][None, :, None] * e[0][None, None, :]
    return V

def surface(V, color, level):
    """由上往下看的等值面：找到每條視線第一次超過門檻的深度，再依法向量打光。"""
    m = V > level * V.max(); hit = m.any(0); z = np.where(hit, m.argmax(0), 0); i, j = np.indices(z.shape); up = np.maximum(z - 1, 0)
    a, b = V[up, i, j], V[z, i, j]; depth = z - np.where(b > a, (b - level * V.max()) / np.maximum(b - a, 1e-9), 0)
    n = np.stack([g[z, i, j] for g in np.gradient(-V)], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    light = np.array([-.72, -.5, -.48]); shade = np.clip(n @ light, 0, 1); near = 1 - (depth - depth[hit].min()) / np.ptp(depth[hit])
    rgb = np.array(color) * (.42 + .62 * shade[..., None]) * (.72 + .28 * near[..., None]) + .22 * shade[..., None] ** 12
    return np.dstack([np.clip(rgb, 0, 1), hit.astype(float)])

def tile(name, draw, face="white"):
    fig = plt.figure(figsize=(2, 2)); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); draw(ax)
    fig.savefig(DIR / f"tile-{name}.webp", facecolor=face, dpi=160, pil_kwargs={"quality": 86}); plt.close(fig)

rng = np.random.default_rng(4); c, d = np.cos(.62), np.sin(.62); tilt = np.array([[1, 0, 0], [0, c, -d], [0, d, c]]) @ rot_z(-.35)[0]
FINE = 144; A, B = (2.05 * (m - molecule(0.0).mean(0)) @ tilt.T for m in (molecule(0.0), molecule(-1.1))); dots = dict(widths=np.full(200, 1.7), amps=np.ones(200))
# 顯微照片：九顆方向不同的粒子
N, box = 360, 88; obj = np.zeros((N, N)); xy = np.array([(62, 70), (178, 58), (296, 78), (74, 186), (190, 176), (300, 196), (60, 300), (184, 296), (298, 306)]) + rng.integers(-10, 11, (9, 2))
for (x, y), p in zip(xy, project(random_rotations(9, rng), box, centers=molecule(0.0), **dots)): obj[y - 44:y + 44, x - 44:x + 44] += p
H = ctf(N, 1.6, pixel=2.0, B=30); clean = -apply_ctf(obj, H); clean /= clean.std(); drift = np.cumsum(rng.normal(size=(24, 2)), 0) * .9
frames = np.stack([np.roll(clean, np.rint(d).astype(int), (0, 1)) + 7 * rng.normal(size=clean.shape) for d in drift])
fixed = np.mean([np.roll(f, -np.rint(d).astype(int), (0, 1)) for f, d in zip(frames, drift)], 0)
from scipy.ndimage import gaussian_filter
gray = lambda im, s: (lambda g: dict(X=g, cmap="gray", vmin=np.quantile(g, .004), vmax=np.quantile(g, .996)))(gaussian_filter(im, s))
tile("movie", lambda a: a.imshow(**gray(frames[0], .8))); tile("motion", lambda a: a.imshow(**gray(fixed, 1.0)))
def picks(a):
    a.imshow(**gray(fixed, 1.0)); [a.add_patch(plt.Circle(p, 40, fill=False, ec="#f59e0b", lw=2.2)) for p in xy]
tile("pick", picks)
# 功率譜：左半是資料，右半是擬合的 CTF²
f = np.fft.fftshift(np.fft.fftfreq(N)) * N; R = np.hypot(*np.meshgrid(f, f)); h2 = np.fft.fftshift(ctf(N, 1.6, pixel=2.0, B=12) ** 2)
ps = gaussian_filter(h2 * rng.exponential(size=(N, N)) + .10 * rng.exponential(size=(N, N)), 1.3); show = np.where(np.meshgrid(f, f)[0] < 0, ps, h2 + .10)[90:270, 90:270]
tile("ctf", lambda a: a.imshow(show, cmap="gray", vmax=.95))
# 二維類別平均：每類 60 張、已對齊的影像
views = random_rotations(4, np.random.default_rng(21)); means = [add_noise(np.repeat(project(v[None], 72, centers=molecule(0.0), **dots), 60, 0), .08, rng)[0].mean(0) for v in views]
tile("class2d", lambda a: a.imshow(**gray(np.block([means[:2], means[2:]]), .7)))
# 三維：低解析度、兩種構形、高解析
BLUE, TEAL, GOLD = (.36, .56, .90), (.20, .66, .56), (.93, .63, .25)
low, hiA, midA, midB = density(A, 9.0, FINE), density(A, 3.0, FINE), density(A, 5.0, FINE), density(B, 5.0, FINE)
tile("initial", lambda a: a.imshow(surface(low, BLUE, .30), interpolation="bicubic")); tile("refine", lambda a: a.imshow(surface(hiA, BLUE, .32), interpolation="bicubic"))
def pair(a):
    a.set_xlim(0, 200); a.set_ylim(200, 0); a.imshow(surface(midA, TEAL, .32), extent=(-10, 128, 138, 0), interpolation="bicubic"); a.imshow(surface(midB, GOLD, .32), extent=(72, 210, 208, 70), interpolation="bicubic")
tile("class3d", pair)
# FSC：兩個獨立半圖
Fv = np.fft.fftn(hiA); k = np.rint(np.sqrt(sum(q ** 2 for q in np.meshgrid(*[np.fft.fftfreq(FINE) * FINE] * 3, indexing="ij")))).astype(int).ravel(); half = [Fv + np.fft.fftn(rng.normal(scale=2.2, size=hiA.shape)) for _ in (0, 1)]
add = lambda q: np.bincount(k, q.ravel())[:44]; fsc = add((half[0] * half[1].conj()).real) / np.sqrt(add(abs(half[0]) ** 2) * add(abs(half[1]) ** 2)); cut = int(np.argmax(fsc < .143))
def curve(a):
    a.set_xlim(-4, 45); a.set_ylim(-.16, 1.12); a.plot([0, 0, 43], [1.05, 0, 0], color="#98a2b3", lw=1.6); a.axhline(.143, .08, .96, color="#c0392b", ls=(0, (4, 3)), lw=1.6); a.plot(fsc, color="#1f5fbf", lw=3); a.plot(cut, .143, "o", color="#c0392b", ms=7)
tile("fsc", curve)
def model(a):
    o = np.argsort(-A[:-1, 2]); c = plt.cm.viridis(np.linspace(.05, .9, len(A))); a.set_xlim(-72, 72); a.set_ylim(72, -72); a.imshow(surface(hiA, (.80, .85, .93), .20), extent=(-72, 72, 72, -72), interpolation="bicubic", alpha=.45)
    for i in o:
        if i != 149: a.plot(*A[i:i + 2, :2].T, color=c[i], lw=4.2, solid_capstyle="round")
tile("model", model); value(cut=cut)
print("流程小圖 10 張，由同一個模擬分子產生")
