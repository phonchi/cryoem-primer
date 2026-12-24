"""一維多參考對齊：先對齊、EM、雙頻譜，誰撐得住低訊雜比？"""
import numpy as np
from scipy.optimize import minimize
from _lab import plt, save, value, BLUE, ORANGE, GREEN, PURPLE, GRAY

def em(Y, x, s2, iters=800, tol=1e-5):
    """位移均勻、σ² 已知。E 步：每個位移的事後機率；M 步：移回來加權平均。"""
    L = Y.shape[1]; idx = (np.arange(L)[None] - np.arange(L)[:, None]) % L        # x[idx[l]] 是 x 右移 l
    for k in range(iters):
        G = Y @ x[idx].T / s2                                                     # <y_i, T_l x>/σ²；‖T_l x‖ 都相同，可省略
        W = np.exp(G - G.max(1, keepdims=True)); W /= W.sum(1, keepdims=True)
        S = W.T @ Y / len(Y)                                                      # 第 l 列：以 w_il 加權的 y_i 總和
        new = np.array([S[np.arange(L), (n + np.arange(L)) % L].sum() for n in range(L)])
        done = np.linalg.norm(new - x) < tol * np.linalg.norm(x); x = new
        if done: break
    return x, k + 1

def invariants(Y, s2):
    """平均、功率譜、雙頻譜，扣掉雜訊造成的偏差。F 是未正規化的 DFT，E|F ε|² = Lσ²。"""
    n, L = Y.shape; mu = Y.mean(); F = np.fft.fft(Y - mu); k = np.arange(L)
    P = np.mean(np.abs(F) ** 2, 0) - L * s2
    B = np.zeros((L, L), complex)
    for a in range(0, n, 20000):                                                  # 分批，省記憶體
        f = F[a:a + 20000]
        for i in k: B[i] += np.sum(f[:, [i]] * f * f[:, (i + k) % L].conj(), 0)   # B(i,j) = F(i)F(j)F(i+j)*
    return mu, np.maximum(P, 0), B / n                                            # 減掉平均後，雙頻譜的偏差為 0

def invert(P, B, grid=60):
    """由雙頻譜求 DFT：低頻推高頻得到起點，再對相位做最小平方。L 為奇數、訊號為實數。"""
    L = len(P); h = L // 2; k = np.arange(L); S = (k[:, None] + k) % L
    w = np.sqrt(P); C = B.conj() * w[:, None] * w * w[S]; C[0] = 0; C[:, 0] = 0; C[k, -k] = 0
    full = lambda a: np.exp(1j * np.r_[0, a, -a[::-1]])                           # z(−m) = z(m)*
    def J(a): z = full(a); return -np.real(np.sum(z[:, None] * z * z[S].conj() * C)) / np.abs(C).sum()
    cand = []
    for al in 2 * np.pi / L * np.arange(grid) / grid:                             # z(1) 的相位；整數位移剛好差 2π/L
        a = [al]
        for m in range(2, h + 1): a.append(np.angle(sum(np.exp(1j * (a[i-1] + a[m-i-1])) * C[i, m - i] for i in range(1, m))))
        cand.append(np.array(a))
    return w * full(minimize(J, min(cand, key=J), method="BFGS").x)

# hide
def hard(Y, x, iters=50):
    L = Y.shape[1]; idx = (np.arange(L)[None] - np.arange(L)[:, None]) % L
    for _ in range(iters):
        l = (Y @ x[idx].T).argmax(1); S = np.stack([Y[l == j].sum(0) if (l == j).any() else np.zeros(L) for j in range(L)]) / len(Y)
        x = np.array([S[np.arange(L), (n + np.arange(L)) % L].sum() for n in range(L)])
    return x
def err(h, x): return min(np.sum((np.roll(h, s) - x) ** 2) for s in range(len(x))) / np.sum(x ** 2)
rng = np.random.default_rng(2); L, n = 11, 20000
m = np.linspace(1.4, .7, L // 2); f = np.zeros(L // 2 + 1, complex); f[1:] = m * np.exp(2j * np.pi * rng.random(L // 2)); f[0] = .5
x = np.fft.irfft(f, L); x /= x.std()                                            # 每個頻率都有訊號，相位隨機
print("訊號的 |DFT|（以 √L 為單位）最小值：%.2f" % (np.abs(np.fft.fft(x))[1:6].min() / np.sqrt(L)))
snrs = 10. ** np.array([1, .5, 0, -.25, -.5, -.75, -1, -1.25]); R = np.zeros((len(snrs), 4)); its = []; reps = 2
print("  SNR     已知位移   硬對齊    雙頻譜     EM      EM 迭代次數")
for i, s in enumerate(snrs):
    it = []
    for r in range(reps):
        sg = 1 / np.sqrt(s); l = rng.integers(0, L, n); X = x[(np.arange(L)[None] - l[:, None]) % L]
        E = rng.normal(scale=sg, size=X.shape); Y = X + E
        mu, P, B = invariants(Y, sg ** 2); f = invert(P, B); f[0] = L * mu; xb = np.real(np.fft.ifft(f))
        xe, k = em(Y.astype(np.float32), (Y[0] / (1 + sg ** 2)).astype(np.float32), np.float32(sg ** 2)); it.append(k)
        R[i] += [np.sum(E.reshape(-1)[((l[:, None] + np.arange(L)) % L + np.arange(n)[:, None] * L)].mean(0) ** 2) / np.sum(x ** 2), err(hard(Y, x), x), err(xb, x), err(xe, x)]
    its.append(np.mean(it)); print(f"{s:7.3f}  " + "  ".join(f"{v / reps:8.5f}" for v in R[i]) + f"   {its[-1]:6.0f}")
R /= reps
fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.7), gridspec_kw={"width_ratios": [1.5, 1]})
for j, (c, lab) in enumerate([(GRAY, "已知位移"), (ORANGE, "硬對齊（從真值開始）"), (PURPLE, "雙頻譜"), (BLUE, "EM")]): ax[0].loglog(snrs, R[:, j], "o-", color=c, label=lab, ms=4)
q = np.array([.06, .3]); ax[0].loglog(q, .012 * (q / q[0]) ** -3, "--", color=GREEN, lw=1.3); ax[0].text(.085, .0012, "斜率 −3", color=GREEN, ha="right")
ax[0].set_xlabel("SNR"); ax[0].set_ylabel("相對平方誤差"); ax[0].legend(fontsize=9, loc="upper right"); ax[0].set_ylim(1e-6, 3); ax[0].set_title("20,000 個觀測")
ax[1].loglog(snrs, its, "o-", color=BLUE); ax[1].set_xlabel("SNR"); ax[1].set_title("EM 需要的迭代次數")
save(fig, "mra")
sl = lambda j, a, b: np.polyfit(np.log(snrs[a:b]), np.log(R[a:b, j]), 1)[0]
print("低 SNR 端（0.56 到 0.10）的斜率：雙頻譜 %.1f，EM %.1f；已知位移 %.1f" % (sl(2, 3, 7), sl(3, 3, 7), sl(0, 3, 7)))
value(sb=sl(2, 3, 7), se=sl(3, 3, 7), so=sl(0, 3, 7), sehi=sl(3, 0, 2), it0=its[0], itl=its[-3], **{f"o{i}": v for i, v in enumerate(R[:, 0])}, **{f"h{i}": v for i, v in enumerate(R[:, 1])}, **{f"b{i}": v for i, v in enumerate(R[:, 2])}, **{f"e{i}": v for i, v in enumerate(R[:, 3])})
