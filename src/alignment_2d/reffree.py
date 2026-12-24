"""無參考對齊：從亂擺的影像開始，讓平均自己長出來。"""
import numpy as np
from _al import PART, align, shift_grid, undo, ang_err
from _lab import plt, save, show, steps, value, BLUE, ORANGE, GRAY
from _spa import project, random_rotations, rot_z, add_noise

def ref_free(Y, S, iters=8, rng=None, nth=120, trace=None):
    """每輪：對齊到目前的平均，再重算平均。回傳姿態與平均影像。"""
    n = len(Y); psi = rng.uniform(0, 2 * np.pi, n); t = np.zeros((n, 2))
    for k in range(iters + 1):
        Z = undo(Y, psi, t); A = Z.mean(0)
        if trace is not None: trace.append((A, psi.copy(), t.copy()))
        if k < iters: psi, t, _ = align(Y, A, S, nth)
    return psi, t, A

# hide
rng = np.random.default_rng(0); L, n = 48, 150; S = shift_grid(4); R0 = random_rotations(1, np.random.default_rng(3))
clean = project(R0, L, **PART)[0]
psi0 = rng.uniform(0, 2 * np.pi, n); t0 = S[rng.integers(0, len(S), n)]; X = project(rot_z(psi0) @ np.repeat(R0, n, 0), L, t0, **PART)
Rm = lambda p: np.stack([np.stack([np.cos(p), -np.sin(p)], -1), np.stack([np.sin(p), np.cos(p)], -1)], -2)
def spread(p, t, q, s):
    """兩組姿態只差一個共同的剛體變換 g 時為 0；回傳扣掉最佳 g 之後每張影像的像素誤差（半徑 12 像素內的均方根）。"""
    d = np.exp(1j * (p - q)); g = np.angle(d.mean())
    u = np.einsum("nij,nj->ni", Rm(-p), t) ; v = np.einsum("nij,nj->ni", Rm(-q), s)            # 參考座標中的位移
    rot = np.abs(np.exp(1j * (p - q - g)) - 1) ** 2 * 12 ** 2 / 2
    w = v @ Rm(np.array(-g)).T
    e = u - w; e = e - np.median(e, 0); return np.sqrt(rot + (e ** 2).sum(1))
Y, _ = add_noise(X, .15, rng); tr = []; ref_free(Y, S, 7, np.random.default_rng(1), trace=tr)
def align_to_truth(A):
    p, t, _ = align(A[None], clean, S, 180); return undo(A[None], p, t)[0]
g = np.hypot(*np.meshgrid(np.arange(L) - L // 2, np.arange(L) - L // 2)) <= 18
cc = [np.corrcoef(align_to_truth(A)[g], clean[g])[0, 1] for A, *_ in tr]
er = [np.median(spread(p, t, psi0, t0)) for _, p, t in tr]
# 穩定性：同一批影像，不同起點
res = {}
for snr in (.3, .1, .05, .025, .0125):
    Ys, _ = add_noise(X, snr, np.random.default_rng(9)); r = [ref_free(Ys, S, 8, np.random.default_rng(10 + j))[:2] for j in range(3)]
    e = np.concatenate([spread(*r[i], *r[j]) for i in range(3) for j in range(i)]); tru = np.concatenate([spread(*q, psi0, t0) for q in r])
    res[snr] = (np.mean(e < 3), np.mean(tru < 3)); print(f"SNR {snr:<7}：兩次對齊一致（誤差 < 3 像素）{res[snr][0]:.2f}，和真值一致 {res[snr][1]:.2f}")
fig, ax = plt.subplots(figsize=(6, 3.2)); k = list(res)
ax.semilogx(k, [res[s][0] for s in k], "o-", color=BLUE, label="不同起點互相一致（不需要真值）"); ax.semilogx(k, [res[s][1] for s in k], "s--", color=ORANGE, label="和真值一致")
ax.set_xlabel("SNR（每像素）"); ax.set_ylabel("影像比例"); ax.set_ylim(0, 1.05); ax.set_xticks(k, k); ax.minorticks_off(); ax.legend(fontsize=9); save(fig, "stability")
value(cc0=cc[0], cc1=cc[1], ccl=cc[-1], er0=er[0], erl=er[-1], **{f"s{i}": res[s][0] for i, s in enumerate(k)}, **{f"t{i}": res[s][1] for i, s in enumerate(k)})
frames = []
for i, (A, p, t) in enumerate(tr):
    fig, ax = plt.subplots(1, 3, figsize=(8.4, 2.8), gridspec_kw={"width_ratios": [1, 1, 1.4]})
    show(ax[0], undo(Y[:1], p[:1], t[:1])[0], "第 1 張影像，依目前姿態擺放"); show(ax[1], A, "目前的平均"); ax[0].title.set_fontsize(10)
    ax[2].plot(er[: i + 1], "o-", color=BLUE); ax[2].set_xlim(-.3, len(tr) - .7); ax[2].set_ylim(0, max(er) * 1.1); ax[2].set_xlabel("輪數"); ax[2].set_title("姿態誤差中位數（像素）")
    frames.append((fig, "每張影像隨機轉一個角度，平均是一團模糊的圓。它沒有角度資訊，但已經標出粒子的中心。" if i == 0 else f"第 {i} 輪：對齊到上一輪的平均再重算。平均與乾淨影像的相關是 {cc[i]:.2f}，姿態誤差的中位數是 {er[i]:.1f} 像素。", [1, 2] if i == 0 else [4, 5, 6]))
steps("reffree-steps", frames, """
    # 無參考對齊(Y[1..n], 迭代次數)
    每張影像隨機給一個角度 ψ_i，位移 t_i = 0
    A ← 依 (ψ_i, t_i) 擺正後的平均
    repeat
      for each 影像 i
        (ψ_i, t_i) ← 使 <y_i, g·A> 最大的旋轉與位移
      A ← 依新姿態擺正後的平均
    until 姿態不再改變
    return A, (ψ_i, t_i)
    """)
