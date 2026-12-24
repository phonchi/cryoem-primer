"""離焦能估多準：Fisher 資訊、模擬與擬合解析度。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY
from _ctf import CS, LAM, W

def chi(k, z):
    return np.pi * LAM * z * k ** 2 - np.pi / 2 * CS * LAM ** 3 * k ** 4 + np.arcsin(W)

def spectrum(k, z, S, N, B):
    """期望功率：訊號 S 乘 CTF² 與包絡，加上平滑背景 N。"""
    return S * np.sin(chi(k, z)) ** 2 * np.exp(-B * k ** 2 / 2) + N

def fisher(k, n_ind, z, S, N, B):
    """每個頻率有 n_ind 個獨立的週期圖值，各自服從指數分布。"""
    dP = S * np.sin(2 * chi(k, z)) * np.pi * LAM * k ** 2 * np.exp(-B * k ** 2 / 2)
    return np.sum(n_ind * (dP / spectrum(k, z, S, N, B)) ** 2)

# hide
rng = np.random.default_rng(4)
px, n, z0, B, N = 1.5, 256, 18000.0, 60.0, 1.0
r = np.arange(9, 100); k = r / (n * px); k = k[(k > 1 / 30) & (k < 1 / 4)]; per = np.pi * k * n * px      # 每圈獨立係數（扣掉共軛對稱）
grid = np.arange(-1500, 1501, 10.0)
def estimate(S, M, reps):
    nu = np.round(per * M); P0 = spectrum(k, z0, S, N, B)
    X = P0 * rng.gamma(nu, 1 / nu, size=(reps, len(k)))                                   # 圈平均的週期圖
    P = np.stack([spectrum(k, z0 + d, S, N, B) for d in grid])
    ll = -(X @ (nu / P).T) - np.sum(nu * np.log(P), 1)                                    # Whittle 對數概似
    c = np.abs(np.sin(chi(k, (z0 + grid)[:, None]))) ; A = np.sqrt(X) - np.sqrt(N)
    c2 = c - c.mean(1, keepdims=True); A2 = A - A.mean(1, keepdims=True)
    cc = A2 @ c2.T / np.linalg.norm(c2, axis=1)                                            # 一般的相關係數
    def refine(s):
        i = np.clip(np.argmax(s, 1), 1, len(grid) - 2); a, b, d = [s[np.arange(len(s)), i + q] for q in (-1, 0, 1)]
        return grid[i] + 5 * (a - d) / (a - 2 * b + d)
    return np.sqrt(np.mean(refine(ll) ** 2)), np.sqrt(np.mean(refine(cc) ** 2)), 1 / np.sqrt(fisher(k, nu, z0, S, N, B))
Ss = np.array([0.03, 0.05, 0.1, 0.2, 0.4, 0.8]); res = np.array([estimate(S, 16, 3000) for S in Ss])
part = 1 / np.sqrt(fisher(k, per / 4, z0, 0.1, N, B)) ; whole = 1 / np.sqrt(fisher(k, per * 100, z0, 0.1, N, B))
print("訊號／背景   最大概似   相關係數   下限（Å）"); [print(f"{s:8.2f} {a[0]:10.1f} {a[1]:10.1f} {a[2]:10.1f}") for s, a in zip(Ss, res)]
fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
ax[0].loglog(Ss, res[:, 2], color=GRAY, label="Cramér–Rao 下限"); ax[0].loglog(Ss, res[:, 0], "o", color=BLUE, label="Whittle 最大概似"); ax[0].loglog(Ss, res[:, 1], "s", color=ORANGE, label="相關係數")
ax[0].set_xlabel("訊號／背景"); ax[0].set_title("離焦的均方根誤差（Å）"); ax[0].legend(fontsize=8.5); ax[0].set_xticks(Ss, [f"{s:g}" for s in Ss]); ax[0].minorticks_off(); ax[0].set_yticks([5, 10, 30, 100, 300], ["5", "10", "30", "100", "300"])
kk = np.linspace(.03, .3, 1500); inf = kk * (np.sin(2 * chi(kk, z0)) * kk ** 2 * np.exp(-B * kk ** 2 / 2) / (0.1 * np.sin(chi(kk, z0)) ** 2 * np.exp(-B * kk ** 2 / 2) + 1)) ** 2
ax[1].fill_between(kk, inf / inf.max(), color=BLUE, alpha=.6, lw=0); ax[1].set_title("離焦資訊在各頻率的分布"); ax[1].set_xlabel("空間頻率（1/Å）")
kr = np.linspace(.05, .5, 200)
for d, c in [(100, GREEN), (250, BLUE), (500, ORANGE)]: ax[2].plot(kr, np.exp(-(np.pi * LAM * d * kr ** 2) ** 2 / 2), color=c, label=f"離焦誤差 {d} Å")
ax[2].legend(fontsize=8.5); ax[2].set_title("離焦誤差造成的包絡"); ax[2].set_xlabel("空間頻率（1/Å）")
save(fig, "defocus_info")
tol = lambda d: d ** 2 / (2 * LAM)
print(f"相位誤差到 90° 的離焦誤差：4 Å 為 {tol(4):.0f} Å，3 Å 為 {tol(3):.0f} Å，2 Å 為 {tol(2):.0f} Å")
value(t4=tol(4) / 10, t3=tol(3) / 10, t2=tol(2) / 10, part=part, whole=whole, ratio=part / whole, ml=res[2, 0], cc=res[2, 1], crb=res[2, 2], ccl=res[0, 1], mll=res[0, 0], crl=res[0, 2],
      e3=float(np.exp(-(np.pi * LAM * 250 / 9) ** 2 / 2)))
