"""哪些頻率提供偵測、位移與旋轉的資訊；五個姿態參數的下界。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN
from _spa import ctf, project, random_rotations

L, px, h = 64, 3.0, 1e-3
def rotvec(w):
    """旋轉向量 → 旋轉矩陣（Rodrigues 公式）。"""
    a = np.linalg.norm(w); K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]) / a
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K

def pose_jacobian(R):
    """投影的 DFT 對 (tx, ty, 傾斜 x, 傾斜 y, 平面內旋轉 z) 的偏微分。"""
    F = lambda R, t: np.fft.fft2(project(R[None], L, shifts=np.array([t]))[0], norm="ortho")
    D = [(F(R, h * np.eye(2)[j]) - F(R, -h * np.eye(2)[j])) / (2 * h) for j in range(2)]
    D += [(F(rotvec(h * np.eye(3)[j]) @ R, [0, 0]) - F(rotvec(-h * np.eye(3)[j]) @ R, [0, 0])) / (2 * h) for j in range(3)]
    S = F(R, [0, 0]); S[0, 0] = 0                              # 平均亮度不算訊號
    return S, np.array(D)

def bound(S, D, H, rho=20.0):
    """把訊號調成同樣的 ρ，回傳五個參數的標準差下界（位移 Å、角度為度）。"""
    I = np.real(np.einsum("aij,bij->ab", np.conj(D * H), D * H)) * rho ** 2 / (np.abs(S * H) ** 2).sum()
    return np.sqrt(np.diag(np.linalg.inv(I))) * np.array([px, px, *[180 / np.pi] * 3])

rng = np.random.default_rng(11); Rs = random_rotations(40, rng); sd = {}
for df in (0.6, 2.4):
    H = ctf(L, df, pixel=px); sd[df] = np.median([bound(*pose_jacobian(R), H) for R in Rs], 0)
    print(f"離焦 {df} µm，ρ=20：位移 {sd[df][:2].mean():.2f} Å，傾斜 {sd[df][2:4].mean():.1f} 度，平面內旋轉 {sd[df][4]:.1f} 度")
# hide
S, D = pose_jacobian(Rs[0]); k = np.hypot(*np.meshgrid(np.fft.fftfreq(L, px), np.fft.fftfreq(L, px))); b = np.linspace(0, .12, 200)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True); med = {}
for a, df in zip(ax, (0.6, 2.4)):
    H = ctf(L, df, pixel=px)
    for Z, c, nm, key in ((np.abs(S * H) ** 2, ORANGE, "偵測 ρ²", "rho"), ((np.abs(D[:2] * H) ** 2).sum(0), BLUE, "位移", "t"), (np.abs(D[4] * H) ** 2, GREEN, "平面內旋轉", "w")):
        cum = np.array([Z[k <= q].sum() for q in b]) / Z.sum(); a.plot(b, cum, color=c, label=nm); med['h' + key + str(int(df * 10))] = 1 / b[np.argmax(cum >= .5)]
    a.set_title(f"離焦 {df} µm"); a.set_xlabel("只用到這個頻率為止（1/Å）")
ax[0].set_ylabel("占全部資訊的比例"); ax[0].legend(fontsize=9); save(fig, "crb_freq")
print("累積到一半資訊的解析度（Å）：", {a: round(float(v), 1) for a, v in med.items()})
value(**med, sdt6=sd[.6][:2].mean(), sdt24=sd[2.4][:2].mean(), sdr6=sd[.6][2:4].mean(), sdr24=sd[2.4][2:4].mean(), sdz6=sd[.6][4], sdz24=sd[2.4][4])
# show
