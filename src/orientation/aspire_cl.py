"""ASPIRE 的 common line 方法：投票同步化、三倍矩陣同步化與 SDP。"""
from _asp import VERSION
import numpy as np
from aspire.abinitio import CLSync3N, CLSyncVoting, CommonlineSDP
from aspire.noise import WhiteNoiseAdder
from aspire.source import Simulation
from aspire.volume import Volume
from _spa import volume
from _ops import angle, molecule, register
from _lab import value

L, n = 32, 60; V = Volume(volume(L, *molecule()).astype(np.float32))
clean = Simulation(L=L, n=n, vols=V, offsets=0, amplitudes=1, dtype=np.float32, seed=3)
signal = clean.projections[:].asnumpy().var()

def run(method, snr, **kw):
    src = Simulation(L=L, n=n, vols=V, offsets=0, amplitudes=1, dtype=np.float32, seed=3, noise_adder=WhiteNoiseAdder(var=signal / snr))
    est = method(src, n_theta=72, max_shift=0.0, shift_step=1, **kw)
    est.estimate_rotations()
    Rhat, R = (r.astype(float).transpose(0, 2, 1) for r in (est.rotations, src.rotations))   # ASPIRE 的 R 是本站的 Rᵀ
    aligned, err, flip, _ = register(Rhat, R)                            # 扣掉全域旋轉與鏡像
    return err, np.mean(angle(aligned, R) > 30), flip

print("ASPIRE", VERSION, "　", n, "張影像")
print("SNR　　方法　　　　　　誤差中位數　誤差 >30° 的比例")
for snr in (32, 8, 2):
    for name, m in (("CLSyncVoting", CLSyncVoting), ("CLSync3N", CLSync3N), ("CommonlineSDP", CommonlineSDP)):
        e, bad, flip = run(m, snr)
        print(f"{snr:3d}　　{name:<14s}　　{e:6.1f}°　　　{bad:.2f}")
        value(**{f"{name[2:6].lower()}{snr}": e, f"b_{name[2:6].lower()}{snr}": bad})
