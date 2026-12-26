"""由候選機率圖定位 Cα：固定門檻加分群，對照自適應門檻加回饋式 NMS。"""
import numpy as np
import sklearn
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from sklearn.cluster import DBSCAN, MeanShift
from _lab import plt, save, show, value, steps, BLUE, ORANGE, GREEN, PURPLE, RED, GRAY
from _chain import two_helices, gauss_map

SIZE = 48


def prob_map(ca, q, s, rng, noise=0.06):
    """模擬網路輸出：q 是整張圖的把握程度，s 是峰寬；另加 6 個假峰與平滑雜訊。"""
    fake = rng.uniform(8, SIZE - 8, (6, 3))
    V = np.minimum(gauss_map(ca, SIZE, 1.0, s), 1) + 0.6 * gauss_map(fake, SIZE, 1.0, s)
    e = gaussian_filter(rng.normal(size=V.shape), 0.7)
    return np.clip(q * V + noise * q * e / e.std(), 0, 1)


def greedy_group(P, thr=0.4, r=2.0):
    """固定門檻；由高到低，把半徑 r 內的體素併成一群，取平均座標。"""
    pts = np.argwhere(P > thr).astype(float)
    if len(pts) == 0:
        return np.zeros((0, 3))
    pts = pts[np.argsort(-P[P > thr], kind="stable")]
    tree, used, out = cKDTree(pts), np.zeros(len(pts), bool), []
    for i in range(len(pts)):
        if not used[i]:
            j = [k for k in tree.query_ball_point(pts[i], r) if not used[k]]
            used[j] = True; out.append(pts[j].mean(0))
    return np.array(out)


def nms(pts, p, r):
    order = np.argsort(-p, kind="stable"); pts = pts[order]
    tree, dead, keep = cKDTree(pts), np.zeros(len(pts), bool), []
    for i in range(len(pts)):
        if not dead[i]:
            keep.append(i); dead[tree.query_ball_point(pts[i], r)] = True
    return pts[keep]


def adaptive(P, n_seq, lam=2.0, m=0.9, r=1.9, trace=None):
    """門檻由序列長度決定，NMS 半徑由結果數目回饋調整。"""
    target = int(n_seq * lam)
    tau = max(0.1, 0.95 * np.sort(P.ravel())[-target])
    S = P >= tau * m
    pts, p = np.argwhere(S).astype(float), P[S]
    for _ in range(5):
        c = nms(pts, p, r)
        if trace is not None:
            trace.append((r, c, tau * m, len(pts), target))
        if len(c) > 1.5 * target:
            r *= 1.2
        elif len(c) < 0.7 * target:
            r *= 0.8
        else:
            break
    return c


def cluster(P, model, thr=0.4):
    pts = np.argwhere(P > thr).astype(float)
    if len(pts) == 0:
        return np.zeros((0, 3))
    lab = model.fit_predict(pts)
    return np.array([pts[lab == k].mean(0) for k in range(lab.max() + 1)]).reshape(-1, 3)


def score(c, ca, R=2.0):
    """2 Å 內一對一配對：precision、recall、IoU、配對距離的均方根。"""
    if len(c) == 0:
        return [0, 0, 0, np.nan]
    d = cdist(c, ca); i, j = linear_sum_assignment(np.where(d <= R, d - 100, 0))
    h = d[i, j][d[i, j] <= R]
    return [len(h) / len(c), len(h) / len(ca), len(h) / (len(c) + len(ca) - len(h)), np.sqrt(np.mean(h ** 2)) if len(h) else np.nan]


METHODS = {"固定門檻＋2 Å 合併": lambda P, n: greedy_group(P),
           "固定門檻＋mean shift": lambda P, n: cluster(P, MeanShift(bandwidth=1.7, bin_seeding=True)),
           "固定門檻＋DBSCAN": lambda P, n: cluster(P, DBSCAN(eps=1.1, min_samples=4)),
           "自適應＋回饋 NMS，λ=2": lambda P, n: adaptive(P, n),
           "自適應＋回饋 NMS，λ=1": lambda P, n: adaptive(P, n, lam=1.0)}

if __name__ == "__main__":
    ca = two_helices()["CA"]; n = len(ca)
    qs, ss, REP = [1.0, 0.7, 0.5, 0.35], [0.7, 1.0, 1.3, 1.6], 8
    A, B = np.zeros((5, 4, REP, 4)), np.zeros((5, 4, REP, 4))
    for r in range(REP):
        for k in range(4):
            Pa = prob_map(ca, qs[k], 1.0, np.random.default_rng(r)); Pb = prob_map(ca, 0.7, ss[k], np.random.default_rng(r))
            for a, f in enumerate(METHODS.values()):
                A[a, k, r], B[a, k, r] = score(f(Pa, n), ca), score(f(Pb, n), ca)
    MA, MB = np.nanmean(A, 2), np.nanmean(B, 2)
    print("scikit-learn", sklearn.__version__, f"；{n} 顆 Cα，{REP} 次重複，配對半徑 2 Å")
    print("把握程度 q（峰寬 1.0 Å）", qs)
    for a, k in enumerate(METHODS):
        print(f"  {k:<20s} IoU {np.round(MA[a, :, 2], 2)}  recall {np.round(MA[a, :, 1], 2)}")
    print("峰寬（把握程度 0.7）", ss)
    for a, k in enumerate(METHODS):
        print(f"  {k:<20s} IoU {np.round(MB[a, :, 2], 2)}  precision {np.round(MB[a, :, 0], 2)}  誤差(Å) {np.round(MB[a, :, 3], 2)}")
    value(n=n, **{f"q{a}{k}": MA[a, k, 2] for a in range(5) for k in range(4)}, **{f"s{a}{k}": MB[a, k, 2] for a in range(5) for k in range(4)},
          **{f"e{a}": MA[a, 1, 3] for a in range(5)}, **{f"rc{a}{k}": MA[a, k, 1] for a in range(5) for k in range(4)}, **{f"pr{a}": MA[a, 1, 0] for a in range(5)})

# hide
    fig, ax = plt.subplots(1, 2, figsize=(10.8, 3.8))
    C = [ORANGE, GREEN, PURPLE, BLUE, RED]
    for a, k in enumerate(METHODS):
        ax[0].plot(qs, MA[a, :, 2], "o-", color=C[a], label=k); ax[1].plot(ss, MB[a, :, 2], "o-", color=C[a])
    ax[0].invert_xaxis(); ax[0].axvline(.4, color=GRAY, ls=":", lw=1.2)
    ax[0].set(xlabel="機率圖的把握程度（右邊較差）", ylabel="IoU", title="整體機率變低", ylim=(0, 1.02)); ax[1].set(xlabel="峰寬（Å）", title="峰變寬", ylim=(0, 1.02))
    ax[0].legend(fontsize=8.5, loc="lower left")
    save(fig, "locate")

    P = prob_map(ca, 0.7, 1.3, np.random.default_rng(3)); tr = []
    adaptive(P, n, lam=1.0, r=1.1, trace=tr)
    fr = []
    for t, (r, c, th, ns, tg) in enumerate(tr):
        fig, ax = plt.subplots(1, 2, figsize=(9.4, 4.1), width_ratios=[1.1, 1])
        show(ax[0], P.max(1).T, "機率圖的最大投影", origin="lower", cmap="gray_r")
        ax[0].plot(ca[:, 0], ca[:, 2], "+", color=RED, ms=9, label="真 Cα"); ax[0].plot(c[:, 0], c[:, 2], "o", mfc="none", color=BLUE, ms=8, label="保留點")
        ax[0].set(xlim=(10, 38), ylim=(8, 40)); ax[0].legend(fontsize=9, loc="upper right")
        ax[1].axhspan(.7 * tg, 1.5 * tg, color=GREEN, alpha=.15); ax[1].plot([len(x[1]) for x in tr[:t + 1]], "o-", color=BLUE)
        ax[1].set(xlim=(-.3, max(len(tr) - 1, 1) + .3), ylim=(0, 1.1 * max(len(x[1]) for x in tr)), xlabel="迭代", ylabel="保留點數", title="綠帶是目標範圍"); ax[1].set_xticks(range(len(tr)))
        s = score(c, ca)
        end = "落在範圍內，停止。" if .7 * tg <= len(c) <= 1.5 * tg else "太多，下一次半徑乘 1.2。" if len(c) > tg else "太少，下一次半徑乘 0.8。"
        fr.append((fig, f"半徑 {r:.2f} Å：{ns} 個過門檻的體素留下 {len(c)} 個，目標是 {tg} 個。{end}precision {s[0]:.2f}，recall {s[1]:.2f}。", [2, 3, 4, 6] if t == 0 else [6, 7, 8, 9]))
    steps("nms_steps", fr, """
    # 自適應門檻與回饋式 NMS(P, N, λ, m, r)
    N_t ← λ N                               # 由序列長度估計目標數
    τ ← max(0.1, 0.95 × 第 N_t 大的機率)
    S ← {i : P_i ≥ m τ}
    重複至多 5 次：
        C ← NMS(S, P, r)
        若 |C| > 1.5 N_t：r ← 1.2 r
        否則若 |C| < 0.7 N_t：r ← 0.8 r
        否則停止
    輸出：C
    """)
