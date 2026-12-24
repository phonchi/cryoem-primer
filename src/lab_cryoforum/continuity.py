"""繞固定軸轉一圈：四種表示法的數值會不會跳。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, RED, PURPLE, GRAY
from _rep import quat_to_R, to_quad, to_six, to_euler, from_euler, from_six, from_quad, angle, random_quat

t = np.linspace(0, 2 * np.pi, 721)
axis = np.array([1, 2, 2]) / 3
q = np.c_[np.cos(t / 2), np.sin(t / 2)[:, None] * axis]
q *= np.where(q[:, :1] < 0, -1, 1)                    # 固定取 w ≥ 0
R = quat_to_R(q)
reps = {"Euler 角": to_euler(R), "四元數（w ≥ 0）": q, "六維表示": to_six(R), "四元數外積": to_quad(q)}

step = np.deg2rad(.5)                                  # 相鄰兩個旋轉相差 0.5 度
jump = {k: np.linalg.norm(np.diff(v, axis=0), axis=1).max() / step for k, v in reps.items()}
# hide
rng = np.random.default_rng(0); Q = random_quat(2000, rng); RR = quat_to_R(Q)
rt = [angle(from_euler(to_euler(RR)), RR).max(), angle(from_six(to_six(RR)), RR).max(), angle(quat_to_R(from_quad(to_quad(Q))[0]), RR).max()]
fig, ax = plt.subplots(1, 4, figsize=(12, 2.9))
for a, (k, v) in zip(ax, reps.items()):
    w = v.copy(); bad = np.r_[False, np.abs(np.diff(v, axis=0)).max(1) > .5]; w[bad] = np.nan
    a.plot(np.rad2deg(t), w, lw=1.5); a.set_title(k); a.set_xlabel("繞軸轉的角度"); a.set_xticks([0, 180, 360])
    for b in np.rad2deg(t[bad]): a.axvline(b, color=GRAY, ls=":", lw=1.2)
save(fig, "continuity")
print("相鄰旋轉差 0.5 度時，表示法最大變化 ÷ 0.5 度")
for k, v in jump.items(): print(f"{k}\t{v:8.2f}")
print(f"\n編碼再解碼的最大角度誤差：{max(rt):.1e} 弧度")
value(e=jump["Euler 角"], q=jump["四元數（w ≥ 0）"], s=jump["六維表示"], m=jump["四元數外積"])
