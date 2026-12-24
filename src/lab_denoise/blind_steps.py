"""用小型神經網路做 blind-spot 訓練，逐輪記錄看得到的損失與看不到的誤差。"""
import numpy as np
from sklearn.neural_network import MLPRegressor
from _lab import plt, steps, show, value, BLUE, GREEN, ORANGE
from _den import views, colored, offsets, lag

def patches(y, off):
    return np.stack([lag(y, *o).ravel() for o in off], 1)

def blind_train(ytr, y, x, s2, off, epochs, rng):
    """輸入：周圍像素；目標：中心像素。只用 ytr 訓練；(y, x) 是沒參加訓練的影像，拿來記錄損失與誤差。"""
    X, t, V = patches(ytr, off) / ytr.std(), ytr.ravel(), patches(y, off) / ytr.std()
    net = MLPRegressor(hidden_layer_sizes=(48, 24), alpha=0, learning_rate_init=2e-3, batch_size=512, random_state=0)
    hist = [(np.nan, np.nan, 0 * y)]
    for _ in range(epochs):
        for part in np.array_split(rng.permutation(len(t)), 4):
            net.partial_fit(X[part], t[part])
        f = net.predict(V).reshape(y.shape)
        hist.append((np.mean((f - y) ** 2) - s2, np.mean((f - x) ** 2), f))
    return hist

# hide
rng = np.random.default_rng(3); s2 = 4.0; xt, x = views(120, rng), views(40, rng); off = offsets(3, True); N = 8
H = {"白雜訊": (y := x + 2 * rng.normal(size=x.shape), blind_train(xt + 2 * rng.normal(size=xt.shape), y, x, s2, off, N, rng))}
H["相鄰像素相關"] = (y := x + colored(x.shape, 2, rng), blind_train(xt + colored(xt.shape, 2, rng), y, x, s2, off, N, rng))
txt = ["第 0 輪：網路還沒看過資料。左兩欄是乾淨影像與含雜訊的輸入，上列雜訊逐像素獨立，下列相鄰像素相關。"]
for t in range(1, N + 1):
    a, b = H["白雜訊"][1][t], H["相鄰像素相關"][1][t]
    txt.append(f"第 {t} 輪。白雜訊：損失減去 $\\sigma^2$ 是 {a[0]:.2f}，真實誤差 {a[1]:.2f}。"
               f"相關雜訊：損失減去 $\\sigma^2$ 是 {b[0]:.2f}，真實誤差 {b[1]:.2f}。")
frames = []
for t in (0, 1, 2, 4, N):
    fig, ax = plt.subplots(2, 4, figsize=(9.2, 4.5), gridspec_kw={"width_ratios": [1, 1, 1, 1.5]})
    for r, (nm, (yy, h)) in enumerate(H.items()):
        v = dict(vmin=x[5].min(), vmax=x[5].max())
        show(ax[r, 0], x[5], "乾淨影像" if r == 0 else "", **v); show(ax[r, 1], yy[5], "輸入" if r == 0 else "")
        show(ax[r, 2], h[t][2][5], "網路輸出" if r == 0 else "", **v); ax[r, 0].set_ylabel(nm)
        k = np.arange(t + 1); a = ax[r, 3]
        a.plot(k, [q[1] for q in h[: t + 1]], "o-", color=GREEN, label="真實誤差"); a.plot(k, [q[0] for q in h[: t + 1]], "s--", color=BLUE, label="損失 − σ²")
        a.axhline(0, color="#c9d1dc", lw=1); a.set_xlim(.5, N + .5); a.set_ylim((0, .4) if r == 0 else (-4.2, 4.2))
        if r == 0: a.legend(fontsize=9, ncol=2, loc="upper right")
        else: a.set_xlabel("輪數")
    frames.append((fig, txt[t], [1] if t == 0 else [3, 4, 5, 6]))
steps("blind-steps", frames, """
    # BlindSpotTrain(Y)
    初始化網路 f
    repeat
      隨機挑影像與像素 j
      u ← 像素 j 周圍的值，不含 y_j
      損失 ← (f(u) − y_j)²
      沿梯度更新 f
    until 損失不再下降
    return f
    """)
w, c = H["白雜訊"][1][-1], H["相鄰像素相關"][1][-1]
print(f"白雜訊　　　損失 − σ² = {w[0]:.3f}，真實誤差 = {w[1]:.3f}\n相鄰像素相關　損失 − σ² = {c[0]:.3f}，真實誤差 = {c[1]:.3f}")
value(wl=w[0], wr=w[1], cl=c[0], cr=c[1])
