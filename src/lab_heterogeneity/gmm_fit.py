"""用高斯混合表示結構：由含雜訊的投影學出運動方向與每張影像的潛在變數。"""
import numpy as np
from _spa import CENTERS, WIDTHS, AMPS, grid, random_rotations, project
from _lab import plt, steps, value, BLUE, ORANGE, GREEN, GRAY

def render(c, R, L):
    """每顆高斯的投影 g (n,K,L²)，以及影像對中心位置的導數 J (n,K,3,L²)。"""
    X, Y = grid(L); p = np.einsum("nij,nkj->nki", R, c)
    dx, dy = X.ravel() - p[..., :1], Y.ravel() - p[..., 1:2]; w2 = WIDTHS[None, :, None] ** 2
    g = AMPS[None, :, None] * np.sqrt(2 * np.pi * w2) * np.exp(-(dx ** 2 + dy ** 2) / (2 * w2))
    J = (R[:, None, 0, :, None] * dx[:, :, None] + R[:, None, 1, :, None] * dy[:, :, None]) * (g / w2)[:, :, None]
    return g, J                                               # 鏈鎖律：∂/∂c = Rᵀ(∂/∂p)

def fit(y, R, c0, s2, rng, iters=12):
    """解碼器 c(z) = c0 + z·D。交替做 Gauss–Newton：先更新每張影像的 z，再更新共用的 D。"""
    n, L = len(y), y.shape[-1]; Y = y.reshape(n, -1); D = rng.normal(size=c0.shape) * .3; z = np.zeros(n); hist = [(D.copy(), z.copy(), np.nan)]
    for _ in range(iters):
        for _ in range(3):
            g, J = render(c0 + z[:, None, None] * D, R, L); r = Y - g.sum(1); h = np.einsum("nkjp,kj->np", J, D)
            z = z + np.clip((np.sum(h * r, 1) / s2 - z) / (np.sum(h * h, 1) / s2 + 1), -1, 1)      # 先驗 z ~ N(0,1)
        g, J = render(c0 + z[:, None, None] * D, R, L); r = Y - g.sum(1); A = (z[:, None, None, None] * J).reshape(n, -1, L * L)
        H = np.einsum("nap,nbp->ab", A, A, optimize=True); D = D + np.linalg.solve(H + 1e-3 * np.trace(H) / len(H) * np.eye(len(H)), np.einsum("nap,np->a", A, r)).reshape(D.shape)
        s = z.std(); z, D = z / s, D * s; hist.append((D.copy(), z.copy(), np.mean(r ** 2) / s2))
    return hist

# hide
rng = np.random.default_rng(2); L, n, snr = 32, 400, .1; R = random_rotations(n, rng); t = rng.uniform(-1, 1, n); ang = np.deg2rad(40) * t; piv = CENTERS[0]; mv = [1, 4]
c = np.repeat(CENTERS[None], n, 0); rel = CENTERS[mv] - piv; co, si = np.cos(ang), np.sin(ang)
for j, v in zip(mv, rel): c[:, j] = piv + np.stack([co * v[0] - si * v[1], si * v[0] + co * v[1], 0 * co + v[2]], 1)
x = project(R, L, centers=c); s2 = x.var() / snr; y = x + s2 ** .5 * rng.normal(size=x.shape)
H = fit(y, R, CENTERS, s2, np.random.default_rng(5)); true = np.zeros_like(CENTERS); true[mv] = np.stack([-rel[:, 1], rel[:, 0], 0 * rel[:, 0]], 1) * np.deg2rad(40) * t.std()
sg = np.sign(np.sum(H[-1][0] * true)); corr = [0 if h[1].std() == 0 else sg * np.corrcoef(h[1], t)[0, 1] for h in H]; cosd = [sg * np.sum(h[0] * true) / np.linalg.norm(h[0]) / np.linalg.norm(true) for h in H]
frames = []
for k in (0, 1, 2, 4, 12):
    D, z, ls = H[k]; fig, ax = plt.subplots(1, 4, figsize=(11, 2.9)); ax[0].imshow(y[0], cmap="gray"); ax[0].set_title("一張輸入影像"); ax[0].set_xticks([]); ax[0].set_yticks([])
    ax[1].scatter(CENTERS[:, 0], CENTERS[:, 1], s=60 * WIDTHS ** 2, color="#dbe5f4", edgecolor=BLUE)
    for p, a, b in zip(CENTERS, true, sg * D): ax[1].annotate("", p[:2] + 2.2 * a[:2], p[:2], arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=4, alpha=.45)) if np.any(a) else None; ax[1].annotate("", p[:2] + 2.2 * b[:2], p[:2], arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.6)) if np.hypot(*b[:2]) > .35 else None
    ax[1].set_xlim(-12, 14); ax[1].set_ylim(-12, 14); ax[1].set_aspect("equal"); ax[1].set_title("運動方向（綠：真值）"); ax[1].set_xticks([]); ax[1].set_yticks([])
    ax[2].scatter(40 * t, sg * z, s=5, color=BLUE); ax[2].set_ylim(-3.2, 3.2); ax[2].set_xlabel("真實轉角（度）"); ax[2].set_title("潛在變數 z")
    ax[3].plot(range(k + 1), corr[: k + 1], "o-", color=BLUE, label="z 與轉角的相關"); ax[3].plot(range(k + 1), cosd[: k + 1], "s--", color=ORANGE, label="方向的 cos"); ax[3].set_xlim(-.4, 12.4); ax[3].set_ylim(-1.05, 1.1); ax[3].legend(fontsize=8.5, loc="lower right"); ax[3].set_xlabel("輪數")
    frames.append((fig, "起點：每顆高斯的運動方向是很小的隨機向量（圖中只畫夠長的箭頭），潛在變數全為 0。" if k == 0 else f"第 {k} 輪：$z$ 與真實轉角的相關 {corr[k]:.2f}，運動方向與真值的 $\\cos$ 是 {cosd[k]:.2f}。", [1, 2] if k == 0 else [4, 5, 6]))
steps("gmm-steps", frames, """
    # GMMFit(Y, R, 中心 c0)
    D ← 隨機；z ← 0
    repeat
      畫出 c0 + z_i D 的投影，算殘差與導數
      每張影像：用殘差更新 z_i（Gauss–Newton，先驗 N(0,1)）
      合併全部影像：解線性方程更新 D
    until 不再改變
    return D, z
    """)
print("輪  z 與轉角的相關  方向 cos  殘差／σ²"); [print(f"{k:2d} {corr[k]:10.3f} {cosd[k]:12.3f} {H[k][2]:10.4f}") for k in (1, 2, 4, 12)]
value(corr=corr[-1], cos=cosd[-1], still=np.abs(H[-1][0][[0, 2, 3, 5]]).max(), move=np.abs(H[-1][0][mv]).max())
