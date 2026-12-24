"""呼叫 RELION 指令與讀寫 MRC 的小工具。"""
import re
import subprocess
from pathlib import Path

import mrcfile
import numpy as np

def relion(cmd, cwd, **opt):
    """執行 relion_<cmd> --鍵 值 …；值為 True 時只給旗標。"""
    args = [a for k, v in opt.items() for a in ([f"--{k}"] if v is True else [f"--{k}", str(v)])]
    r = subprocess.run([f"relion_{cmd}", *args], cwd=cwd, capture_output=True, text=True, timeout=280)
    if r.returncode:
        raise RuntimeError(r.stdout[-1500:] + r.stderr[-1500:])
    return r.stdout

def relion_version():
    out = subprocess.run(["relion_postprocess", "--version"], capture_output=True, text=True).stdout
    return re.search(r"version:\s*(\S+)", out).group(1)

def write_mrc(path, x, pixel):
    with mrcfile.new(path, overwrite=True) as m:
        m.set_data(np.asarray(x, np.float32)); m.voxel_size = pixel

def read_mrc(path):
    with mrcfile.open(path, permissive=True) as m:
        return np.array(m.data, float)

def star_table(path, block):
    """讀 STAR 檔中 data_<block> 的 loop_ 或單筆表格，回傳 {欄名: 值}。"""
    text = Path(path).read_text().split(f"data_{block}\n", 1)[1].split("\ndata_")[0]
    cols = re.findall(r"^_(\S+)(?:[ \t]+(.*))?$", text, re.M)
    if "loop_" not in text:
        return {k: v.strip() for k, v in cols}
    rows = [l.split() for l in text.splitlines() if l.strip() and not l.startswith(("_", "loop_", "#"))]
    return {k: np.array([float(r[i]) if re.fullmatch(r"[-+.\deEnaif]+", r[i]) else np.nan for r in rows]) for i, (k, _) in enumerate(cols)}
