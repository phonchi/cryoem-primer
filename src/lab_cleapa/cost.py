"""每走一單位長度要付多少成本：能量總和與能量線積分的差別。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, RED, GRAY, PURPLE
from _land import A, B, C, energy

F = lambda p: np.maximum(energy(p), 0)
u = np.linspace(0, 1, 2000)[:, None]
direct = A + u * (B - A)
bent = np.where(u < .5, A + 2 * u * (C - A), C + (2 * u - 1) * (B - C))

def total(path, m):
    """∫ F exp(-F/m) ds；m 是資料的局部維度，m = 無限大就是能量線積分。"""
    f, ds = F(path), np.linalg.norm(np.diff(path, axis=0), axis=1)
    c = f * np.exp(-f / m)
    return ((c[1:] + c[:-1]) / 2 * ds).sum()

ms = [2, 4, 8, np.inf]
T = {m: (total(direct, m), total(bent, m)) for m in ms}
# hide
fig, ax = plt.subplots(figsize=(5.6, 3.5)); f = np.linspace(0, 8, 300)
for m, c in zip(ms, (RED, ORANGE, GREEN, GRAY)): ax.plot(f, f * np.exp(-f / m), color=c, label="能量線積分" if np.isinf(m) else f"局部維度 {m}")
ax.set_ylim(0, 6); ax.set_xlabel("能量（kT）"); ax.set_ylabel("每單位長度的成本（相對值）"); ax.legend(fontsize=9)
save(fig, "cost")
print("局部維度   直線    經過 C   較便宜")
for m in ms: print(f"{str(m):>6s} {T[m][0]:9.2f} {T[m][1]:9.2f}   {'直線' if T[m][0] < T[m][1] else '經過 C'}")
value(**{f"{k}{'inf' if np.isinf(m) else m}": T[m][i] for m in ms for i, k in enumerate("db")})
