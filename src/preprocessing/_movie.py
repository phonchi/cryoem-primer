"""合成影片：粒子與非晶冰一起移動，影格是 Poisson 計數。"""
import numpy as np
from _spa import ctf, project, random_rotations

def fshift(img, s):
    """把影像往 +s = (sx, sy) 平移，用 Fourier 相位，可為小數。"""
    k = np.fft.fftfreq(img.shape[-1])
    ph = np.exp(-2j * np.pi * (k[None, :] * s[0] + k[:, None] * s[1]))
    return np.real(np.fft.ifft2(np.fft.fft2(img) * ph))

def specimen(L, n, rng, pixel=2.0, defocus=1.5, ice=0.6, box=40, B=60.0):
    """n 顆粒子加上非晶冰，再乘 CTF。回傳平均 0、標準差 1 的影像與粒子中心。"""
    xy = []
    while len(xy) < n:
        c = rng.uniform(box / 2 + 4, L - box / 2 - 4, 2)
        if all(np.hypot(*(c - q)) > 0.8 * box for q in xy):
            xy.append(c)
    xy = np.array(xy).round().astype(int).reshape(-1, 2)
    obj = np.zeros((L, L))
    for (x, y), p in zip(xy, project(random_rotations(n, rng), box) if n else []):
        obj[y - box // 2:y + box // 2, x - box // 2:x + box // 2] += p / 12
    obj += ice * rng.normal(size=(L, L))
    out = np.real(np.fft.ifft2(np.fft.fft2(obj) * -ctf(L, defocus, pixel=pixel, B=B)))
    return (out - out.mean()) / out.std(), xy

def expose(clean, traj, per_px, contrast, rng, gain=1.0):
    """每個影格在位移 traj[i] 處曝光；per_px 是每個影格每像素的平均電子數。"""
    return np.stack([rng.poisson(per_px * np.clip(1 + contrast * fshift(clean, s), 0, None)) * gain for s in traj]).astype(np.float32)
