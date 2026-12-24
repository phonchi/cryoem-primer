"""安靜地載入 ASPIRE：log 寫到暫存資料夾，關掉進度條。"""
import atexit
import logging
import os
import shutil
import tempfile
import warnings
_cwd = os.getcwd(); _d = tempfile.mkdtemp(); os.chdir(_d); atexit.register(shutil.rmtree, _d, True)
warnings.filterwarnings("ignore")
import aspire  # noqa: E402
from aspire import config  # noqa: E402
os.chdir(_cwd)                      # 載入時才需要換資料夾，之後切回來
config["logging"]["tqdm_disable"] = True
logging.disable(logging.WARNING)
VERSION = aspire.__version__
