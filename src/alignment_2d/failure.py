"""雜訊大到什麼程度，最高的相關就不再是對的那一個？"""
import numpy as np
from scipy.stats import norm
from _al import PART, align, shift_grid, ang_err
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY
from _spa import project, random_rotations, rot_z, add_noise

def p_correct(snr_mf, M):
    """M 個候選互相正交時，正確候選勝出的機率；snr_mf = ‖a‖/σ。"""
    u = np.linspace(-9, 9, 4001) + snr_mf
    return np.trapezoid(norm.pdf(u - snr_mf) * norm.cdf(u) ** (M - 1), u)

# hide
rng = np.random.default_rng(5); q = np.linspace(0, 9, 19); cols = (BLUE, ORANGE, GREEN)
fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.5))
for M, c in zip((10, 1000, 20000), cols):
    ax[0].plot(q, [p_correct(v, M) for v in q], color=c, label=f"{M:,} 個候選"); ax[0].axvline(np.sqrt(2 * np.log(M)), color=c, ls=":", lw=1.2)
    sim = []
    for v in q[::3]:
        n = 1500; top = v + rng.normal(size=n)
        mx = norm.ppf(rng.random(n) ** (1 / (M - 1)))                       # M−1 個標準常態的最大值，直接由反函數抽樣
        sim.append(np.mean(top > mx))
    ax[0].plot(q[::3], sim, "o", ms=4, color=c)
    print(f"M = {M:6d}：√(2 ln M) = {np.sqrt(2*np.log(M)):.2f}，該處正確機率 {p_correct(np.sqrt(2*np.log(M)), M):.2f}")
ax[0].set_xlabel("匹配濾波訊雜比 ‖a‖/σ"); ax[0].set_ylabel("選對的機率"); ax[0].set_title("候選互相正交"); ax[0].legend(fontsize=9)
L, n = 48, 300; R0 = random_rotations(1, np.random.default_rng(3)); a = project(R0, L, **PART)[0]; S = shift_grid(4)
psi = rng.uniform(0, 2 * np.pi, n); t = S[rng.integers(0, len(S), n)]
X = project(rot_z(psi) @ np.repeat(R0, n, 0), L, t, **PART)
snrs = np.array([.4, .2, .1, .05, .025, .0125, .006]); ok, med = [], []
print("\nSNR     ‖a‖/σ   大錯比例   其餘的角度誤差（均方根）")
for s in snrs:
    Y, sig = add_noise(X, s, rng); p, u, _ = align(Y, a, S, nth=120)
    e = ang_err(p, psi); d = np.hypot(*(u - t).T); good = (e < 20) & (d < 2.5); ok.append(good.mean()); med.append(np.sqrt(np.mean(e[good] ** 2)))
    print(f"{s:.4f}  {np.linalg.norm(a) / sig:6.1f}   {1 - good.mean():.2f}      {med[-1]:.1f}°")
da = (project(rot_z(1e-3) @ R0, L, **PART)[0] - project(rot_z(-1e-3) @ R0, L, **PART)[0]) / 2e-3
sg = np.sqrt(X.var() / snrs); crb = np.degrees(sg / np.linalg.norm(da))
ax[1].semilogx(snrs, 1 - np.array(ok), "o-", color=ORANGE, label="大錯的比例"); ax[1].set_ylabel("大錯的比例"); ax[1].set_xlabel("SNR（每像素）"); ax[1].set_title("粒子影像：旋轉加位移")
b = ax[1].twinx(); b.semilogx(snrs, med, "s-", color=BLUE); b.semilogx(snrs, crb, "--", color=BLUE); b.set_ylabel("沒有大錯者的角度誤差（度）", color=BLUE); b.set_ylim(0, 14); b.spines["right"].set_visible(True)
ax[1].plot([], [], "s-", color=BLUE, label="小誤差（右軸）"); ax[1].plot([], [], "--", color=BLUE, label="小誤差的線性化預測"); ax[1].legend(fontsize=8.5, loc="upper right"); ax[1].set_ylim(0, 1.05)
print("線性化預測的角度標準差：", np.round(crb, 1))
value(M1=np.sqrt(2 * np.log(20000)), pth=p_correct(np.sqrt(2 * np.log(20000)), 20000), **{f"bad{i}": 1 - o for i, o in enumerate(ok)}, **{f"e{i}": m for i, m in enumerate(med)}, **{f"c{i}": m for i, m in enumerate(crb)}, **{f"mf{i}": np.linalg.norm(a) / s for i, s in enumerate(sg)})
save(fig, "failure")
