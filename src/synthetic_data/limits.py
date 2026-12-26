"""流程停在 80% 與 6 度，是資料的極限還是流程的極限？把參考圖或姿態換成真值再算一次。"""
import numpy as np
from scipy.stats import norm
from _data import L, make
from _ops import ft2
from _pipe import angle, classify, half_plane, noise_spectrum, phase, reconstruct, search, slices, whiten
from _run import SCHEDULE, start

d = make(); d = {k: d[k] for k in ("V", "y", "H", "R", "t", "z")}; good = d["z"] < 2; z = d["z"][good]
Y, H = whiten(ft2(d["y"]), d["H"], noise_spectrum(d["y"], 17)); Y, H, R, t = Y[good], H[good], d["R"][good], d["t"][good]
R0, t0, half = (a[good] for a in start(d)); m = half_plane(L, 10)

def accuracy(maps, R, t):
    """用兩張參考圖和指定的姿態，把每張影像分給誤差小的一類。"""
    e = [(abs((Y * phase(t, L))[:, m] - H[:, m] * slices(v, R, m)) ** 2).sum(1) for v in maps]
    return np.mean((e[1] < e[0]) == z)

def em(R, t):
    """不給類別，兩類 EM 從隨機分配開始；類別編號任意，取較好的對應。"""
    q = np.mean(classify(Y, H, R, t)[0].argmax(1) == z); return max(q, 1 - q)

def refine(ref):
    """從同一組初始姿態出發，用固定的參考圖搜尋四輪。"""
    Rk, tk = R0.copy(), t0.copy()
    for step, dt, kmax in SCHEDULE:
        for c in (0, 1): i = z == c; Rk[i], tk[i] = search(Y[i], H[i], Rk[i], tk[i], ref[c], step, dt, kmax)
    return np.median(angle(Rk, R))

true = d["V"][:2]; D = np.sqrt((abs(H[:, m] * (slices(true[0], R, m) - slices(true[1], R, m))) ** 2).sum(1))
blur = [reconstruct(Y[z == c], H[z == c], R0[z == c], t0[z == c]) for c in (0, 1)]       # 真類別、初始姿態重建的參考圖
bound = 1 - norm.cdf(-D / np.sqrt(2)).mean(); a = [accuracy(true, R, t), accuracy(true, R0, t0), accuracy(blur, R0, t0), em(R0, t0), em(R, t)]; r = refine(true)
print("分類正確率"); print(f"  理論值（真參考圖、真姿態）　　　　{bound:.1%}")
for s, v in zip(("真參考圖、真姿態　　　　　　　　", "真參考圖、初始姿態　　　　　　　", "真類別重建的參考圖、初始姿態　　", "EM 自己求參考圖、初始姿態　　　　", "EM 自己求參考圖、真姿態　　　　　"), a): print(f"  {s}{v:.1%}")
print(f"角度誤差中位數：初始 {np.median(angle(R0, R)):.1f}°，用真密度圖當參考搜尋四輪後 {r:.1f}°")
# hide
from _lab import value
value(bound=bound, tt=a[0], t0=a[1], b0=a[2], em0=a[3], emt=a[4], r=r, D=np.median(D))
