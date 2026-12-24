"""載入公開套件 componentwise-danco。"""
import os, sys, types


def load():
    """套件唯一用到 numba 的地方是夾角迴圈；沒裝 numba 時用純 Python 執行同一段程式。"""
    try:
        import numba                                              # noqa: F401
    except ImportError:
        nb = types.ModuleType("numba")
        nb.prange = range
        nb.njit = lambda *a, **k: a[0] if a and callable(a[0]) else (lambda f: f)
        sys.modules["numba"] = nb
    if "DANCO_REPO" in os.environ:                                # github.com/phonchi/componentwise-danco
        sys.path.insert(0, os.path.join(os.environ["DANCO_REPO"], "src"))
    from danco import DANCo
    return DANCo
