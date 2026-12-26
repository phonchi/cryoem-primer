"""條件隨機場（CRF）的平均場與 Frank–Wolfe 迭代，以及三種成對特徵的比較。"""
import numpy as np
from scipy.ndimage import gaussian_filter
from _lab import plt, save, show, value, steps, BLUE, ORANGE, GREEN, RED, GRAY
from _mic import micrographs
from _seg import truth, fit, logit, scores

RAD = 5
SHIFTS = [(a, b) for a in range(-RAD, RAD + 1) for b in range(-RAD, RAD + 1) if (a, b) != (0, 0)]


def kernel(feat, ts=2.5, tf=None):
    """截斷在 11×11 視窗的高斯核 k_ij，回傳每個位移一張權重圖；邊界外為 0。"""
    n, m = feat.shape
    K = np.zeros((len(SHIFTS), n, m))
    P = np.pad(feat, RAD, constant_values=np.nan)
    for k, (a, b) in enumerate(SHIFTS):
        g = P[RAD + a:RAD + a + n, RAD + b:RAD + b + m]
        w = -(a * a + b * b) / (2 * ts ** 2) - (0 if tf is None else (feat - g) ** 2 / (2 * tf ** 2))
        K[k] = np.where(np.isnan(g), 0, np.exp(np.nan_to_num(w)))
    d = K.sum(0)                                                 # 對稱正規化 k_ij / sqrt(d_i d_j)
    D = np.pad(1 / np.sqrt(d + 1e-9), RAD)
    for k, (a, b) in enumerate(SHIFTS):
        K[k] *= D[RAD:-RAD, RAD:-RAD] * D[RAD + a:RAD + a + n, RAD + b:RAD + b + m]
    return K


def message(K, q):
    n, m = q.shape
    P = np.pad(q, RAD)
    return sum(K[k] * P[RAD + a:RAD + a + n, RAD + b:RAD + b + m] for k, (a, b) in enumerate(SHIFTS))


def crf(u, K, w, alpha=1.0, iters=10, q=None):
    """u 是粒子對背景的 log odds。alpha=1 就是平行平均場，alpha<1 是帶熵項的 Frank–Wolfe。"""
    sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -40, 40)))
    q = sig(u) if q is None else q
    deg, qs, F = message(K, np.ones_like(u)), [q], []
    ent = lambda p: -np.sum(p * np.log(p + 1e-12) + (1 - p) * np.log(1 - p + 1e-12))
    for t in range(iters + 1):
        Kq = message(K, q)
        F.append(-np.sum(q * u) + w * np.sum(q * (deg - Kq)) - ent(q))     # 自由能（差一個常數）
        if t == iters:
            return qs, np.array(F)
        q = (1 - alpha) * q + alpha * sig(u + w * (2 * Kq - deg))
        qs.append(q)


# hide
if __name__ == "__main__":
    noisy, clean, _, _ = micrographs(9, 0.05, 5)
    T = np.stack([truth(c) for c in clean])
    names = ["只看位置", "加原始灰階", "加分類器的輸出"]
    ws, val, wb, base, res = [0.25, 0.5, 1, 2, 4, 8], {}, {}, {}, {}

    def ker(name, i, u):
        if name == "只看位置":
            return kernel(u)
        z = noisy[i] if name == "加原始灰階" else u
        return kernel(z / z.std(), tf=1.0)

    U = {}
    for tag, sc in (("小視野", (1, 2)), ("大視野", (1, 2, 4, 8))):      # 分類器看得到的範圍不同
        clf = fit(noisy[:3], T[:3], scales=sc)
        U[tag] = [logit(clf, i, sc) for i in noisy]
        base[tag] = np.mean([list(scores(U[tag][i] > 0, T[i]).values()) for i in range(5, 9)], 0)
        print(f"{tag}分類器（測試用 4 張）   IoU  precision  recall    F1")
        print(f"  {'沒有 CRF':<20s}", np.round(base[tag], 3))
        for nm in names:
            Ks = [ker(nm, i, U[tag][i]) for i in (3, 4)]          # 第 3、4 張只用來選 w
            v = val[tag, nm] = [np.mean([scores(crf(U[tag][i], K, w)[0][-1] > .5, T[i])["iou"] for i, K in zip((3, 4), Ks)]) for w in ws]
            w = wb[tag, nm] = ws[int(np.argmax(v))]
            res[tag, nm] = np.mean([list(scores(crf(U[tag][i], ker(nm, i, U[tag][i]), w)[0][-1] > .5, T[i]).values()) for i in range(5, 9)], 0)
            print(f"  {nm:<16s} w={w:<4}", np.round(res[tag, nm], 3))

    i, W = 5, wb["小視野", names[0]]
    U0 = U["小視野"]
    K = ker(names[0], i, U0[i])
    qs, F1 = crf(U0[i], K, W, 1.0, 10)
    _, F2 = crf(U0[i], K, W, 0.5, 10)
    # 反例：只有四鄰居、棋盤起點
    n = 32
    K4 = np.zeros((len(SHIFTS), n, n))
    for k, s in enumerate(SHIFTS):
        if abs(s[0]) + abs(s[1]) == 1:
            K4[k] = 1
    chk = 0.5 + 0.4 * (-1.0) ** np.add.outer(np.arange(n), np.arange(n))
    zero = np.zeros((n, n))
    _, G1 = crf(zero, K4, 1.0, 1.0, 10, chk)
    _, G2 = crf(zero, K4, 1.0, 0.5, 10, chk)
    up = lambda F: int((np.diff(F) > 1e-6 * abs(F[0])).sum())
    print("自由能上升的次數：高斯核 平行/步長0.5", up(F1), up(F2), "　棋盤 平行/步長0.5", up(G1), up(G2))
    for q, tag in (("s", "小視野"), ("b", "大視野")):
        value(**{f"{q}0": base[tag][0], f"{q}p0": base[tag][1], f"{q}r0": base[tag][2]},
              **{f"{q}{k + 1}": res[tag, m][0] for k, m in enumerate(names)}, **{f"{q}w{k + 1}": wb[tag, m] for k, m in enumerate(names)},
              **{f"{q}p{k + 1}": res[tag, m][1] for k, m in enumerate(names)}, **{f"{q}r{k + 1}": res[tag, m][2] for k, m in enumerate(names)})
    value(up1=up(F1), up2=up(F2), ug1=up(G1), ug2=up(G2))

    fig, ax = plt.subplots(1, 4, figsize=(12.6, 3.4))
    show(ax[0], gaussian_filter(noisy[i], 1.5), "顯微照片（平滑後顯示）")
    show(ax[1], T[i], "真遮罩")
    show(ax[2], U0[i] > 0, f"沒有 CRF，IoU {scores(U0[i] > 0, T[i])['iou']:.2f}")
    show(ax[3], qs[-1] > .5, f"CRF 之後，IoU {scores(qs[-1] > .5, T[i])['iou']:.2f}")
    save(fig, "crf")
    fig, ax = plt.subplots(1, 3, figsize=(12.6, 3.5))
    for tag, ls in (("小視野", "-"), ("大視野", "--")):
        for nm, c in zip(names, (BLUE, ORANGE, GREEN)):
            ax[0].plot(ws, np.array(val[tag, nm]) - np.mean([scores(U[tag][j] > 0, T[j])["iou"] for j in (3, 4)]), ls, marker="o", ms=4, color=c, label=nm if ls == "-" else None)
    ax[0].axhline(0, color=GRAY, lw=1)
    ax[0].set_xscale("log", base=2)
    ax[0].set(xlabel="成對項權重 $w$", ylabel="IoU 的改變", title="實線小視野，虛線大視野"); ax[0].legend(fontsize=9)
    for a, A, B, t in ((ax[1], F1, F2, "高斯核"), (ax[2], G1, G2, "四鄰居、棋盤起點")):
        a.plot(A, "o-", color=BLUE, label="平行平均場"), a.plot(B, "s-", color=ORANGE, label="步長 0.5")
        a.set(xlabel="迭代", ylabel="自由能", title=t); a.legend(fontsize=9)
    save(fig, "crf_energy")

    sl = np.s_[60:188, 60:188]
    fr = []
    for t in (0, 1, 2, 3, 5, 10):
        fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.6))
        show(ax[0], qs[t][sl], "粒子機率 $q_i$", vmin=0, vmax=1)
        show(ax[1], qs[t][sl] > .5, "取 0.5 為門檻")
        ax[1].contour(T[i][sl], [.5], colors=RED, linewidths=1)
        ax[2].plot(F1, color=GRAY, lw=1), ax[2].plot(t, F1[t], "o", color=BLUE, ms=9)
        ax[2].set(xlabel="迭代", ylabel="自由能")
        s = scores(qs[t] > .5, T[i])
        chg = "" if t == 0 else f"與起點相比，{int(((qs[t] > .5) != (qs[0] > .5)).sum())} 個像素改變標籤。"
        fr.append((fig, f"第 {t} 次迭代：整張的 IoU {s['iou']:.3f}，precision {s['precision']:.3f}，recall {s['recall']:.3f}。{chg}紅線是真遮罩。", [3] if t == 0 else [5, 6, 7]))
    steps("crf_steps", fr, """
    # 平均場 CRF(u, k, w, T)
    輸入：log odds u、核 k_ij、成對權重 w
    q_i ← sigmoid(u_i)
    重複 T 次：
        m_i ← Σ_j k_ij q_j              # 濾波：收集鄰居的機率
        g_i ← w (2 m_i − Σ_j k_ij)      # 鄰居多半是粒子時為正
        q_i ← sigmoid(u_i + g_i)        # 與 unary 相加再正規化
    輸出：q
    """)
