"""模板比對到非極大值抑制，一步一步看。"""
import numpy as np
from _lab import plt, show, steps, value, BLUE, GREEN, ORANGE, RED
from _mic import RAD, match, micrograph, prf, templates
from _ncc import fast_ncc
from _ncc import MASK
from scipy.ndimage import gaussian_filter, maximum_filter

rng = np.random.default_rng(31); L, n, thr, R = 320, 26, 0.23, 22
y, xy = micrograph(L, n, rng, amp=3.2, junk=3, ramp=2.0); T = templates(10, rng)
one, _ = fast_ncc(y, T[:1], MASK); S, _ = fast_ncc(y, T, MASK)
S[:20] = S[-20:] = 0; S[:, :20] = S[:, -20:] = 0         # 方框超出邊界的位置不挑
above = S >= thr; py, px = np.where(above & (S == maximum_filter(S, 3))); o = np.argsort(-S[py, px]); cand = np.c_[px, py][o]
kept, frames_nms = [], []
for c in cand:
    if all(np.hypot(*(c - k)) >= R for k in kept): kept.append(c)
    if len(kept) == 5 and not frames_nms: frames_nms.append(list(kept))
kept = np.array(kept); ok = match(kept, xy, 7); g = gaussian_filter(y, 1.5); lim = np.percentile(g, [1, 99.5])
def two(l, r):
    fig, ax = plt.subplots(1, 2, figsize=(8.2, 4.2)); l(ax[0]); r(ax[1]); return fig
def mic(a, t="顯微照片（低通後）"): show(a, g, t, vmin=lim[0], vmax=lim[1])
def sc(s, t): return lambda a: show(a, s, t, vmin=0, vmax=S.max())
def tmp(a):
    show(a, np.block([[T[10 * j + i] for j in range(4)] for i in range(4)]), "模板：每列一個方向，每行轉 30°")
def pts(a, P, c, r=None, **k):
    for i, p in enumerate(P):
        a.plot(*p, "+", color=c[i] if isinstance(c, list) else c, ms=7, mew=1.6)
        if r: a.add_patch(plt.Circle(p, r, fill=False, lw=1.3, color=c[i] if isinstance(c, list) else c, **k))
def after(f, *h):
    def q(a): f(a); [x(a) for x in h]; a.set_xlim(0, L - 1); a.set_ylim(L - 1, 0)
    return q
P, Rr, F = prf(ok, n)
fr = [(two(mic, tmp), f"輸入是一張顯微照片與一組模板。模板有 10 個投影方向，每個再取 12 個平面內角度，共 {len(T)} 張。", [1]),
      (two(mic, sc(one, "單一模板的 NCC")), "每張模板掃過整張影像，得到一張分數圖。角度不合的粒子分數不高。", [2, 3]),
      (two(sc(one, "單一模板"), sc(S, "對所有模板取最大")), "對所有模板取最大值。粒子變亮了，但雜訊的最大值也跟著升高。", [4]),
      (two(sc(S, "最大分數"), lambda a: show(a, above, f"分數 ≥ {thr}")), f"設門檻。留下的不是一個個點，而是一團團的像素，共 {int(above.sum())} 個。", [5]),
      (two(lambda a: show(a, above, "過門檻的像素"), after(sc(S, f"{len(cand)} 個局部極大值"), lambda a: pts(a, cand, ORANGE))), "每一團裡找局部極大值。同一顆粒子可能有好幾個。", [6]),
      (two(after(sc(S, "依分數排序，先選 5 個"), lambda a: pts(a, frames_nms[0], BLUE, R, ls="--")), after(sc(S, f"抑制完剩 {len(kept)} 個"), lambda a: pts(a, kept, BLUE, R, ls="--"))), f"非極大值抑制：從最高分開始選，把 {R} 像素內的其他候選刪掉，再選下一個。", [7, 8, 9]),
      (two(after(mic, lambda a: pts(a, xy, ORANGE, RAD)), after(lambda a: mic(a, "綠：正確　紅：錯誤"), lambda a: pts(a, kept, [GREEN if k else RED for k in ok], RAD))), f"和真實位置（左）比較：precision {P:.2f}，recall {Rr:.2f}。", [10])]
steps("picksteps", fr, """
# PickByTemplate(影像 y, 模板 τ₁…τ_Q, 門檻 c, 半徑 R)
for q = 1 … Q
  S_q ← NCC(y, τ_q)                    // FFT，式 (fast)
S ← max_q S_q
M ← {r : S(r) ≥ c}
C ← M 中的局部極大值，依 S 由大到小
for r in C
  if r 與已選的點距離都 ≥ R
    選 r
return 選到的點
""")
print(f"過門檻像素 {int(above.sum())} → 局部極大值 {len(cand)} → 抑制後 {len(kept)}；precision {P:.2f}，recall {Rr:.2f}")
value(px=int(above.sum()), c=len(cand), k=len(kept), p=P, r=Rr)
