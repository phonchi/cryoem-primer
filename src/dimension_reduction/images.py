"""粒子影像的 PCA：主成分裡混了哪些變化？"""
import numpy as np
from _lab import plt, save, show, value, BLUE
from _spa import project, random_rotations, rot_z, ctf, apply_ctf, add_noise

rng = np.random.default_rng(6)
L, n = 32, 2000
R0 = random_rotations(1, rng)
def pcs(X, k=3):
    f = X.reshape(len(X), -1); f = f - f.mean(0)
    u, s, vt = np.linalg.svd(f, full_matrices=False); return vt[:k].reshape(k, L, L), s ** 2 / len(X), u[:, :k] * s[:k]
R = np.repeat(R0, n, 0)
shift = rng.normal(scale=1.2, size=(n, 2)); inpl = rng.normal(scale=np.deg2rad(8), size=n); df = rng.uniform(1.0, 3.0, n)
base = project(R, L)
cases = {"只有位移": project(R, L, shift), "只有平面內旋轉": project(rot_z(inpl) @ R, L),
         "只有離焦": np.stack([apply_ctf(b, ctf(L, d)) for b, d in zip(base, df)])}
fig, ax = plt.subplots(3, 4, figsize=(8.8, 6.4), gridspec_kw={"width_ratios": [1, 1, 1, 1.35]})
par = {"只有位移": shift[:, 0], "只有平面內旋轉": np.rad2deg(inpl), "只有離焦": df}
lab = {"只有位移": "水平位移（像素）", "只有平面內旋轉": "角度（度）", "只有離焦": "離焦（μm）"}
for i, (name, X) in enumerate(cases.items()):
    noisy, _ = add_noise(X, 0.2, rng)
    P, w, sc = pcs(noisy)
    show(ax[i, 0], noisy[0], "含雜訊的一張" if i == 0 else ""); ax[i, 0].set_ylabel(name, fontsize=11)
    for j in range(2):
        show(ax[i, 1 + j], P[j], f"第 {j+1} 主成分" if i == 0 else "", cmap="RdBu_r")
    c = [abs(np.corrcoef(sc[:, j], par[name])[0, 1]) for j in range(2)]; j = int(np.argmax(c))
    ax[i, 3].plot(par[name], sc[:, j], ".", ms=2, color=BLUE, alpha=.5); ax[i, 3].set_xlabel(lab[name]); ax[i, 3].set_ylabel(f"第 {j+1} 主成分係數")
    print(f"{name}：前兩個係數與參數的相關係數（絕對值）{c[0]:.2f}, {c[1]:.2f}")
    value(**{f"c{i}": max(c)})
save(fig, "images")
