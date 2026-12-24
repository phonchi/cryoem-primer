"""自由度公式與數值微分的對照。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY
from _sdr import mpca, df_grid

rng = np.random.default_rng(8)
n, p, q, p0, q0 = 60, 10, 9, 3, 3
A0 = np.linalg.qr(rng.normal(size=(p, p0)))[0]; B0 = np.linalg.qr(rng.normal(size=(q, q0)))[0]
Z = A0 @ (rng.normal(size=(n, p0, q0)) * 2.0) @ B0.T                   # 訊號，雜訊 σ = 1
Y = Z + rng.normal(size=Z.shape)

def fit(Y, a, b, start=None):
    m = Y.mean(0); A, B, lam, xi = mpca(Y - m, a, b, iters=2000, tol=1e-12, B=start)
    return m + A @ (A.T @ (Y - m) @ B) @ B.T, lam, xi, B

def numeric_df(a, b, probes=60, eps=1e-4):
    """隨機方向的中央差分：E[Dᵀ(f(Y+εD) − f(Y−εD))]/(2ε)。"""
    B = fit(Y, a, b)[3]; out = []
    for _ in range(probes):
        D = rng.choice([-1.0, 1.0], size=Y.shape)
        out.append(np.sum(D * (fit(Y + eps * D, a, b, B)[0] - fit(Y - eps * D, a, b, B)[0])) / (2 * eps))
    return np.mean(out), np.std(out) / np.sqrt(probes)

def formula(a, b, pu=None, qu=None):
    """pu, qu 給定時改用大維度那一次的特徵值。"""
    _, lam, xi, _ = fit(Y, pu or a, qu or b); return df_grid(lam, xi, a, b, n)[-1, -1]

# hide
ks = [1, 2, 3, 4, 5]; num, se, f1, f2, cnt = [], [], [], [], []
for k in ks:
    a, b = numeric_df(k, k); num.append(a); se.append(b); f1.append(formula(k, k)); f2.append(formula(k, k, 6, 6))
    cnt.append(p * q + (n - 1) * k * k + k * (p - k) + k * (q - k))
num, se, f1, f2, cnt = map(np.array, (num, se, f1, f2, cnt)); base = p * q + (n - 1) * np.array(ks) ** 2
fig, ax = plt.subplots(figsize=(6.4, 3.5))
ax.errorbar(ks, num - base, 2 * se, fmt="o", color=GREEN, capsize=3, label="數值微分（± 2 標準誤）"); ax.plot(ks, f1 - base, "-", color=BLUE, label="公式，各維度重新配適")
ax.plot(ks, f2 - base, "--", color=ORANGE, label="公式，用 (6,6) 的特徵值"); ax.plot(ks, cnt - base, ":", color=GRAY, label="參數個數")
ax.set_xticks(ks, [f"({k},{k})" for k in ks]); ax.set_xlabel("工作維度，真值是 (3,3)"); ax.set_ylabel("估計子空間用掉的自由度"); ax.legend(fontsize=9); save(fig, "df")
print("維度      數值微分        公式   (6,6)代用   參數個數")
for k, a, s, b, c, d in zip(ks, num, se, f1, f2, cnt): print(f"({k},{k}) {a:9.1f} ± {s:3.1f}{b:9.1f}{c:10.1f}{d:10d}")
value(num3=num[2], se3=se[2], f3=f1[2], u3=f2[2], c3=int(cnt[2]), num1=num[0], f11=f1[0], num5=num[4], f15=f1[4], u5=f2[4], b3=int(base[2]))
