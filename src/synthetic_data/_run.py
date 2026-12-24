"""把各模組接成一條流程；keep 記下每一步的結果，方便之後逐項換成真值。"""
import numpy as np
from _data import make
from _ops import ft2
from _pipe import angle, classify, match_score, noise_spectrum, reconstruct, rotvec, search, two_gaussians, whiten

SCHEDULE = ((4, .7, 10), (3, .5, 13), (2, .35, 15), (1.2, .25, 17))          # 角度步長、位移步長、用到的最高殼層

def start(d, deg=5.0, px=0.7, seed=5):
    """粗略的初始姿態：真值加上誤差，代替第 11 章的初始模型。"""
    rng = np.random.default_rng(seed); R = rotvec(np.radians(deg) * rng.normal(size=(len(d["R"]), 3))) @ d["R"]
    return R, d["t"] + rng.normal(scale=px, size=d["t"].shape), rng.integers(0, 2, len(R))

def pipeline(d):
    """回傳每一步的輸出。只有 start 用到真值。"""
    R0, t0, half = start(d); Y, H = whiten(ft2(d["y"]), d["H"], noise_spectrum(d["y"], 17))
    V0 = reconstruct(Y, H, R0, t0); score = match_score(Y, H, R0, t0, V0, 10); g = two_gaussians(score) > .5
    G, _, ll = classify(Y[g], H[g], R0[g], t0[g]); lab = np.full(len(Y), -1); lab[g] = G.argmax(1)
    R, t, log = R0.copy(), t0.copy(), [(R0.copy(), t0.copy())]
    for step, dt, kmax in SCHEDULE:
        for i in ((half == h) & (lab == c) for h in (0, 1) for c in (0, 1)):
            V = reconstruct(Y[i], H[i], R[i], t[i]); R[i], t[i] = search(Y[i], H[i], R[i], t[i], V, step, dt, kmax)
        log.append((R.copy(), t.copy()))
    if np.mean(lab[(lab >= 0) & (d["z"] < 2)] == d["z"][(lab >= 0) & (d["z"] < 2)]) < .5: lab = np.where(lab >= 0, 1 - lab, -1)   # 類別編號任意，只為了評分
    return dict(Y=Y, H=H, V0=V0, score=score, keep=g, lab=lab, ll=ll, R0=R0, t0=t0, R=R, t=t, half=half, log=log)
