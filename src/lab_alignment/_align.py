"""旋轉對齊與分群的小工具：極座標重取樣、旋轉相關、MRA／ML2D、合成資料。"""
import logging
import numpy as np
from scipy.ndimage import map_coordinates
logging.disable(logging.CRITICAL)
from aspire.noise import WhiteNoiseAdder
from aspire.source import Simulation
from aspire.utils import Rotation
from aspire.volume import Volume
from _spa import random_rotations, rot_z, volume

L, A = 32, 90
RAD = np.arange(1, 15)                                  # 半徑 1 到 14 像素
TH = 2 * np.pi * np.arange(A) / A
AREA = RAD * 2 * np.pi / A                              # 每個極座標格點代表的面積


def polar(Y):
    """影像 (n,L,L) → 極座標 (n, 半徑, 角度)。"""
    c = L // 2; yy = c + RAD[:, None] * np.sin(TH); xx = c + RAD[:, None] * np.cos(TH)
    return np.stack([map_coordinates(y, [yy, xx], order=1) for y in Y])


def rotate(Y, ang):
    """把每張影像轉 ang 弧度（影像座標中由 x 轉向 y）。"""
    g = np.arange(L) - L // 2; X, Z = np.meshgrid(g, g); out = np.empty_like(Y)
    for i, (y, a) in enumerate(zip(Y, ang)):
        c, s = np.cos(a), np.sin(a); out[i] = map_coordinates(y, [-s * X + c * Z + L // 2, c * X + s * Z + L // 2], order=1)
    return out


def corr(FY, FR):
    """旋轉相關 c[i, k, φ] = ∫∫ y_i(r, θ+φ) ref_k(r, θ) r dr dθ，用 FFT 一次算完所有 φ。"""
    return np.fft.irfft(np.einsum("nrf,krf,r->nkf", FY, FR.conj(), AREA, optimize=True), A, axis=2)


def align(Y, refs):
    """每張影像對所有參考圖找最好的旋轉；回傳轉正的影像與角度。"""
    c = corr(np.fft.rfft(polar(Y), axis=2), np.fft.rfft(polar(refs), axis=2))
    r2 = np.einsum("krt,r->k", polar(refs) ** 2, AREA); score = 2 * c - r2[None, :, None]
    phi = score.max(1).argmax(1); return rotate(Y, -TH[phi]), phi


def data(sizes, snr, seed=0):
    """ASPIRE 合成粒子：每個方向 sizes[k] 張，平面內隨機旋轉。"""
    rng = np.random.default_rng(seed); K = len(sizes); z = np.repeat(np.arange(K), sizes); n = len(z)
    a = rng.uniform(0, 2 * np.pi, n); R = random_rotations(K, rng)[z] @ rot_z(a)
    kw = dict(n=n, vols=Volume(volume(L).astype(np.float32)), angles=Rotation(R.astype(np.float32)).angles, offsets=0, amplitudes=1, seed=seed, dtype=np.float32, pixel_size=4.0)
    clean = Simulation(**kw).images[:].asnumpy(); var = clean.var() / snr
    return Simulation(noise_adder=WhiteNoiseAdder(var=var, seed=seed + 1), **kw).images[:].asnumpy(), clean, z, float(np.sqrt(var))


def em2d(Y, K, sigma, soft=True, iters=25, starts=4, seed=0):
    """soft=True：對類別與旋轉加權（ML2D 式）；False：只取最好的一組（k-means 式的 MRA）。取目標值最好的一次。"""
    F = np.fft.rfft(polar(Y), axis=2); n = len(Y); rng = np.random.default_rng(seed); best = (-np.inf,)
    for _ in range(starts):
        pick = rng.permutation(n)[:K]              # 起點：隨機挑 K 張影像
        g = np.zeros((n, K, A)); g[pick, np.arange(K), 0] = 1
        for t in range(iters + 1):
            w = g.sum((0, 2)) + 1e-9; FR = np.einsum("nkf,nrf->krf", np.fft.rfft(g, axis=2).conj(), F, optimize=True) / w[:, None, None]
            r2 = np.einsum("krt,r->k", np.fft.irfft(FR, A, axis=2) ** 2, AREA); e = (corr(F, FR) - r2[None, :, None] / 2) / sigma ** 2
            if soft:
                e = e + np.log(w / n)[None, :, None]; top = e.max((1, 2), keepdims=True); g = np.exp(e - top); s = g.sum((1, 2), keepdims=True); g /= s; obj = (top + np.log(s)).sum()
            else:
                j = e.reshape(n, -1).argmax(1); obj = e.reshape(n, -1).max(1).sum(); g = np.zeros((n, K * A)); g[np.arange(n), j] = 1; g = g.reshape(n, K, A)
        if obj > best[0]:
            best = (obj, g.sum(2).argmax(1), np.fft.irfft(FR, A, axis=2))
    return best[1], best[2]


def scores2d(Y, p0=8, r=12, iters=8):
    """2SDR：p0×p0 的 MPCA 後再用 PCA 留 r 維。"""
    X = Y - Y.mean(0); B = np.linalg.eigh(np.einsum("nij,nik->jk", X, X))[1][:, -p0:]
    for _ in range(iters):
        XB = X @ B; U = np.linalg.eigh(np.einsum("nij,nkj->ik", XB, XB))[1][:, -p0:]
        UX = U.T @ X; B = np.linalg.eigh(np.einsum("nij,nik->jk", UX, UX))[1][:, -p0:]
    W, s, _ = np.linalg.svd((U.T @ X @ B).reshape(len(X), -1), full_matrices=False)
    return W[:, :r] * s[:r]


def same_pose(avg):
    """把參考圖依序轉到和前面最像的那一張同一個角度，免得同一方向因平面內旋轉不同而分成兩群。"""
    out = [avg[0]]
    for a in avg[1:]:
        out.append(align(a[None], np.array(out))[0][0])
    return np.array(out)


def pick_tau(F, cluster, least=10, taus=(1.6, 1.8, 2.0, 2.3, 2.7)):
    """不看答案選 τ：讓張數不少於 least 的群最多；一樣多時，取採用影像較多的。"""
    labs = [cluster(F, t) for t in taus]; cs = [np.bincount(l) for l in labs]
    j = int(np.argmax([(c >= least).sum() + c[c >= least].sum() / (len(F) + 1) for c in cs])); return labs[j], taus[j]


def small_re2dc(Y, sigma, cluster, m=12, rounds=3, least=10, reduce=scores2d, log=None):
    """小型的 RE2DC 迴圈：降維 → 分群 → 取平均 → 全部影像對平均做旋轉對位。小群標成 -1。"""
    X = Y
    for t in range(rounds):
        lab, tau = pick_tau((reduce(X) / sigma).astype(np.float32), cluster, least)
        c = np.bincount(lab); keep = np.argsort(-c); keep = keep[c[keep] >= least]
        avg = np.array([X[lab == g].mean(0) for g in keep]); out = np.full(len(Y), -1)
        for j, g in enumerate(keep):
            out[lab == g] = j
        if log is not None:
            log.append((t, tau, out.copy(), X.copy(), avg))
        if t < rounds - 1:
            X, _ = align(Y, same_pose(avg[:m]))
    return out, avg
