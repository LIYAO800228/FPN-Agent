from __future__ import annotations

import argparse

from 准备公开样例 import prepare
from fpn_agent.基础 import ROOT, read_json
from fpn_agent.缓存 import Cache
from fpn_agent.运行器 import run


def main():
    parser = argparse.ArgumentParser(description="无网络合成回放；不是一次真实模型决策")
    parser.add_argument("--case", default="normal")
    args = parser.parse_args()
    prepare()
    cases = {row["id"]: row for row in read_json(ROOT / "cases/案例集.json")}
    if args.case not in cases:
        parser.error("可用案例：" + ", ".join(cases))
    directory, summary = run(Cache(), cases[args.case])
    print("模式：合成数据＋规则回放，未发送模型请求")
    print("任务状态：", summary["status"])
    print("报告：", directory / "report.html")


if __name__ == "__main__":
    main()
