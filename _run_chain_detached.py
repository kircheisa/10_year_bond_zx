# -*- coding: utf-8 -*-
"""一次性链路启动器: python _run_chain_detached.py [run]
30x4 -> 32 -> 38 -> 51(震荡市开关) -> 40 -> 41 -> 42 -> 43 -> 44 -> 45
日志: data_new/out/_chain_latest.log, 结尾 ALL_DONE 或 CHAIN_FAILED。
"""
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
PY = r"D:/soft/Anaconda3/python.exe"
LOG = BASE / "data_new" / "out" / "_chain_latest.log"

STEPS = [
    [PY, "-X", "utf8", "-W", "ignore", "model_new/30_新版原始数据_特征构建.py"],
    [PY, "-X", "utf8", "-W", "ignore", "model_new/30_新版原始数据_特征构建.py", "--horizon", "10"],
    [PY, "-X", "utf8", "-W", "ignore", "model_new/30_新版原始数据_特征构建.py", "--horizon", "15"],
    [PY, "-X", "utf8", "-W", "ignore", "model_new/30_新版原始数据_特征构建.py", "--horizon", "20"],
    [PY, "-X", "utf8", "-W", "ignore", "model_new/32_派生特征增强.py"],
    [PY, "-X", "utf8", "-W", "ignore", "model_new/38_无买卖行为_特征构建.py"],
    [PY, "-X", "utf8", "model_new/51_震荡市自适应开关.py"],
    [PY, "-X", "utf8", "model_new/40_最新时点预测.py"],
    [PY, "-X", "utf8", "model_new/41_大模型信息修正.py"],
    [PY, "-X", "utf8", "model_new/42_主要因子与LLM解读.py"],
    [PY, "-X", "utf8", "model_new/43_导出PDF.py"],
    [PY, "-X", "utf8", "model_new/44_信号对账.py"],
    [PY, "-X", "utf8", "model_new/52_预测对账Excel.py"],
    [PY, "-X", "utf8", "model_new/45_演示版HTML.py"],
]


def run() -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "w", encoding="utf-8", errors="replace") as f:
        for cmd in STEPS:
            f.write("=== %s\n" % cmd[-1])
            f.flush()
            r = subprocess.run(cmd, cwd=str(BASE), stdout=f,
                               stderr=subprocess.STDOUT)
            f.write("exit=%s\n" % r.returncode)
            f.flush()
            if r.returncode != 0:
                f.write("CHAIN_FAILED\n")
                return
        f.write("ALL_DONE\n")


def spawn() -> None:
    DETACHED = 0x00000008
    subprocess.Popen([PY, "-X", "utf8", str(Path(__file__).resolve()), "run"],
                     cwd=str(BASE), creationflags=DETACHED,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("detached chain started, log:", LOG)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        run()
    else:
        spawn()
