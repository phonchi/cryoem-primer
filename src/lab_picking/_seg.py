"""lab_picking 共用：像素分類器（取代 CNN 的小模型）與遮罩指標。"""
import warnings
import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.linear_model import LogisticRegression
from _mic import micrographs
warnings.filterwarnings("ignore")

SCALES = (1, 2, 4, 8)


def feats(img, scales=SCALES):
    """每個像素用幾種尺度的高斯平滑與兩兩相減當特徵。"""
    g = [gaussian_filter(img, s) for s in scales]
    f = g + [g[i] - g[i + 1] for i in range(len(g) - 1)]
    return np.stack([(a - a.mean()) / a.std() for a in f], -1)


def truth(clean):
    from skimage.filters import threshold_li
    return clean > threshold_li(clean)


def fit(imgs, masks, step=5, scales=SCALES, **kw):
    X = np.concatenate([feats(i, scales)[::step, ::step].reshape(-1, 2 * len(scales) - 1) for i in imgs])
    y = np.concatenate([m[::step, ::step].ravel() for m in masks])
    return LogisticRegression(max_iter=500, **kw).fit(X, y)


def logit(clf, img, scales=SCALES):
    return clf.decision_function(feats(img, scales).reshape(-1, 2 * len(scales) - 1)).reshape(img.shape)


def scores(pred, true):
    tp, fp, fn = (pred & true).sum(), (pred & ~true).sum(), (~pred & true).sum()
    return dict(iou=tp / (tp + fp + fn), precision=tp / max(tp + fp, 1), recall=tp / (tp + fn), f1=2 * tp / (2 * tp + fp + fn))
