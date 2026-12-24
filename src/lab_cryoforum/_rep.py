"""旋轉的四種表示法：編碼、解碼與角度距離。"""
import numpy as np


def quat_to_R(q):
    w, x, y, z = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)


def random_quat(n, rng):
    """SO(3) 上均勻的旋轉；q 與 −q 相同，取 w ≥ 0 的那一個。"""
    q = rng.normal(size=(n, 4)); q /= np.linalg.norm(q, axis=1, keepdims=True)
    return q * np.where(q[:, :1] < 0, -1, 1)


def angle(R1, R2):
    """兩個旋轉的夾角（弧度）。"""
    return np.arccos(np.clip((np.einsum("nij,nij->n", R1, R2) - 1) / 2, -1, 1))


IU = np.triu_indices(4)


def to_quad(q):
    """qqᵀ 的 10 個上三角元素。"""
    return (q[:, :, None] * q[:, None, :])[:, IU[0], IU[1]]


def from_quad(m):
    """還原成 4×4 對稱矩陣 M，取最大特徵值的特徵向量；回傳 (q, A = I − M 的特徵值)。"""
    M = np.zeros((len(m), 4, 4)); M[:, IU[0], IU[1]] = m; M[:, IU[1], IU[0]] = m
    lam, v = np.linalg.eigh(np.eye(4) - M)
    return v[:, :, 0], lam


def to_six(R):
    """前兩行。"""
    return np.concatenate([R[:, :, 0], R[:, :, 1]], 1)


def from_six(a):
    """Gram–Schmidt 正交化。"""
    u = a[:, :3] / np.linalg.norm(a[:, :3], axis=1, keepdims=True)
    v = a[:, 3:] - (u * a[:, 3:]).sum(1, keepdims=True) * u
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return np.stack([u, v, np.cross(u, v)], -1)


def to_euler(R):
    """ZYZ 角 (φ, θ, ψ)，R = Rz(φ) Ry(θ) Rz(ψ)。"""
    return np.stack([np.arctan2(R[:, 1, 2], R[:, 0, 2]), np.arccos(np.clip(R[:, 2, 2], -1, 1)), np.arctan2(R[:, 2, 1], -R[:, 2, 0])], 1)


def from_euler(e):
    def rz(a):
        c, s, o = np.cos(a), np.sin(a), 0 * a
        return np.stack([np.stack([c, -s, o], -1), np.stack([s, c, o], -1), np.stack([o, o, o + 1], -1)], 1)
    c, s, o = np.cos(e[:, 1]), np.sin(e[:, 1]), 0 * e[:, 1]
    ry = np.stack([np.stack([c, o, s], -1), np.stack([o, o + 1, o], -1), np.stack([-s, o, c], -1)], 1)
    return rz(e[:, 0]) @ ry @ rz(e[:, 2])
