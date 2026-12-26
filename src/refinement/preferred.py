"""偏好方向：取樣密度、方向性 FSC，以及傾斜載台的效果。"""
import numpy as np
from _spa import random_rotations, rot_z, volume
from _ops import disc, frame, fsc, ft2, ft3, images, molecule, shells, solve
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, GRAY

rng = np.random.default_rng(6)
L, n = 32, 1200; mol = molecule(); V = volume(L, *mol)

def views(kind, spread=20):
    """投影方向：均勻；集中在 z 軸附近；或集中後再把載台傾斜 40°。"""
    if kind == "均勻": return random_rotations(n, rng)
    a = np.abs(rng.normal(scale=np.radians(spread), size=n)); b = rng.uniform(0, 2 * np.pi, n)
    nu = np.stack([np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)], 1)
    R = rot_z(rng.uniform(0, 2 * np.pi, n)) @ frame(nu)                   # 平面內角度均勻
    if kind == "集中":
        return R
    t = np.radians(40); tilt = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    return tilt @ R                                                      # 在顯微鏡座標繞 x 軸傾斜

def sampling(R, ndir=600):
    """每個方向 k 的相對取樣 Σ_i δ(k·νᵢ)，正規化成均勻時為 1；SCF 是它的調和平均。"""
    i = np.arange(ndir) + .5; z = 1 - 2 * i / ndir; p = np.pi * (1 + 5 ** .5) * i
    k = np.stack([np.sqrt(1 - z ** 2) * np.cos(p), np.sqrt(1 - z ** 2) * np.sin(p), z], 1); w = 0.06
    s = np.mean(np.abs(k @ R[:, 2].T) < w, 1) / w
    return k, s, 1 / np.mean(1 / np.maximum(s, 1 / len(R) / w)), np.mean(s < 0.05)

def cone_fsc(U, W, axis, half=20):
    """只用和 axis 夾角小於 half 度的 Fourier 係數算 FSC。"""
    k = np.arange(L) - L // 2; K = np.meshgrid(k, k, k, indexing="ij"); r = np.sqrt(sum(a ** 2 for a in K)) + 1e-9
    m = abs(K[axis]) / r > np.cos(np.radians(half)); s = shells(L)[m]; a, b = ft3(U)[m], ft3(W)[m]; f = lambda w: np.bincount(s, w, 40)[:16]
    return f((a * b.conj()).real) / np.sqrt(f(abs(a) ** 2) * f(abs(b) ** 2) + 1e-30)

def cone_error(U, axis, half=20):
    """同一個圓錐內，重建和真值的相對誤差；1 代表和填 0 一樣差。"""
    k = np.arange(L) - L // 2; K = np.meshgrid(k, k, k, indexing="ij"); m = abs(K[axis]) / (np.sqrt(sum(a ** 2 for a in K)) + 1e-9) > np.cos(np.radians(half))
    s = shells(L)[m]; a, b = ft3(U)[m], ft3(V)[m]; return np.sqrt(np.bincount(s, abs(a - b) ** 2, 40) / (np.bincount(s, abs(b) ** 2, 40) + 1e-30))[:16]

out = {}
for kind in ("均勻", "集中", "集中後傾斜 40°"):
    R = views(kind); y = images(R, L, mol); s = np.sqrt(images(random_rotations(100, rng), L, mol).var() / .5); Y = ft2(y + rng.normal(scale=s, size=y.shape)) * disc(L)
    h = [solve(Y[j::2], R[j::2], lam=20.0 * L, iters=25) for j in (0, 1)]
    out[kind] = dict(R=R, U=(h[0] + h[1]) / 2, all=fsc(*h), z=cone_fsc(*h, 0), x=cone_fsc(*h, 2), errz=cone_error((h[0] + h[1]) / 2, 0), errx=cone_error((h[0] + h[1]) / 2, 2), scf=sampling(R)[2], empty=sampling(R)[3])
# hide
fig, ax = plt.subplots(2, 4, figsize=(12, 5.4), gridspec_kw={"width_ratios": [1, 1, 1, 1.5]}); names = list(out)
for j, k in enumerate(names):
    nu = out[k]["R"][:, 2]; ax[0, j].scatter(np.arctan2(nu[:, 1], nu[:, 0]), nu[:, 2], s=3, color=(GREEN, ORANGE, BLUE)[j], alpha=.5); ax[0, j].set_title(k); ax[0, j].set_xlabel("方位角"); ax[0, j].set_ylim(-1.05, 1.05); show(ax[1, j], out[k]["U"][:, 16], f"SCF {out[k]['scf']:.2f}", vmin=-.1 * V.max(), vmax=V[:, 16].max())
ax[0, 0].set_ylabel("cos（傾角）"); ax[1, 0].set_ylabel("z（往上）"); x = np.arange(1, 16)
for k, c in zip(names, (GREEN, ORANGE, BLUE)): ax[0, 3].plot(x, out[k]["all"][1:], color=c, label=k); ax[1, 3].plot(x[:8], out[k]["errz"][1:9], color=c); ax[1, 3].plot(x[:8], out[k]["errx"][1:9], ":", color=c)
ax[0, 3].set_title("全部方向的半圖 FSC"); ax[0, 3].legend(fontsize=8.5); ax[1, 3].set_title("和真值的誤差：沿 kz（實線）、kx（虛線）"); ax[0, 3].set_ylim(-.1, 1.05); ax[1, 3].set_ylim(0, 1.3); ax[1, 3].set_xlabel("頻率殼層")
save(fig, "preferred")
cut = lambda f: int(np.nonzero(np.r_[f[1:], -1] < .143)[0][0]); print("角度　　　　　　SCF　沒有資料的方向　FSC 0.143：全部／沿 kx／沿 kz（殼）　第 4 殼誤差：沿 kx／沿 kz")
for i, k in enumerate(names): o = out[k]; print(f"{k:<9s}　{o['scf']:5.2f}　　{o['empty']:.2f}　　　　　　{cut(o['all'])}／{cut(o['x'])}／{cut(o['z'])}　　　　　{o['errx'][4]:.2f}／{o['errz'][4]:.2f}"); value(**{f"scf{i}": o["scf"], f"e{i}": o["empty"], f"a{i}": cut(o["all"]), f"x{i}": cut(o["x"]), f"z{i}": cut(o["z"]), f"ez{i}": o["errz"][4], f"ex{i}": o["errx"][4]})
