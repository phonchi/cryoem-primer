"""位移等於乘相位：整數與小數像素都成立。"""
import numpy as np
from _lab import plt, save, show, value, BLUE, ORANGE
from _spa import project, random_rotations

L = 48; R = random_rotations(1, np.random.default_rng(4)); f = np.fft.fftfreq(L)       # 單位：週期/像素
x = project(R, L)[0]
print("位移（像素）     相位法     最近像素    雙線性內插   （相對於解析位移的誤差）")
for t in [(3.0, -2.0), (0.5, 0.5), (1.3, -0.7)]:
    truth = project(R, L, shifts=np.array([t]))[0]
    phase = np.exp(-2j * np.pi * (f[None] * t[0] + f[:, None] * t[1]))
    a = np.real(np.fft.ifft2(np.fft.fft2(x) * phase))
    roll = lambda i, j: np.roll(x, (j, i), (0, 1))
    b = roll(int(np.rint(t[0])), int(np.rint(t[1])))
    i, j = int(np.floor(t[0])), int(np.floor(t[1])); p, q = t[0] - i, t[1] - j
    c = (1 - p) * (1 - q) * roll(i, j) + p * (1 - q) * roll(i + 1, j) + (1 - p) * q * roll(i, j + 1) + p * q * roll(i + 1, j + 1)
    e = [np.linalg.norm(u - truth) / np.linalg.norm(truth) for u in (a, b, c)]
    print(f"{str(t):14s} {e[0]:10.1e} {e[1]:10.1e} {e[2]:10.1e}")
# hide
value(ph=e[0], nn=e[1], bl=e[2])
