from __future__ import annotations

import argparse
import json
import sys
import time
import uuid

sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding="utf-8")
from fpn_agent.基础 import ROOT, now, read_json, write_json
from fpn_agent.缓存 import Cache
from fpn_agent.展示 import compare
from fpn_agent.运行器 import run


def ask(prompt):
    while True:
        answer = input(prompt + "\n> ").strip()
        if answer:
            return answer
        print("写一句自己的判断即可，不评分；可以说明还不确定。")


def main():
    parser = argparse.ArgumentParser(description="由你先提出假设、改一个条件，真实重跑并复盘；默认完全离线")
    parser.add_argument("--case", default="timeout_once")
    args = parser.parse_args()
    cases = read_json(ROOT / "cases/案例集.json")
    case = next((item for item in cases if item["id"] == args.case), None)
    if not case:
        parser.error("案例不存在；使用启动实操.py --list-cases查看")
    print("本次是离线规则控制器与合成样例，不调用任何付费API。")
    print("案例：" + case["name"])
    hypothesis = ask("先写假设：你预计当前任务会如何结束？改变什么条件可能导致不同结果？")
    allowed = {"max_steps", "max_tool_calls", "max_retries", "max_supplements", "max_read_papers"}
    while True:
        edit = ask("输入你要亲手改变的一项，例如max_retries=0。输入‘提示’查看参数含义：")
        if edit == "提示":
            print("max_steps：决策次数；max_tool_calls：工具预算；max_retries：允许额外重试次数；max_supplements：补检索次数；max_read_papers：每次查看篇数。")
            continue
        try:
            key, value = edit.split("=", 1)
            key, value = key.strip(), int(value)
            if key not in allowed:
                raise ValueError()
            from fpn_agent.基础 import validate_limits
            limits = read_json(ROOT / "configs/练习配置.json")
            limits.update({key: value})
            validate_limits(limits)
            break
        except ValueError:
            print("参数或取值不合法；步数1—12、工具0—12、重试0—1、补检索0—1、查看篇数1—5。")
    reason = ask("为什么改这一项？预计哪一步、哪个结果会变化？")
    cache = Cache()
    first, _ = run(cache, case)
    second, _ = run(cache, case, limits={key: value})
    difference = compare(first, second)
    print("真实运行差异：")
    print(json.dumps(difference, ensure_ascii=False, indent=2))
    conclusion = ask("实际结果与预期是否一致？指出两个运行中的具体步骤或返回码，不要只写‘理解了’：")
    next_action = ask("如果要恢复任务，你会改回哪个条件？哪些情况下仍然不能重试？")
    record = {"created_at": now(), "case": case["id"], "hypothesis": hypothesis, "changed_limit": {key: value},
              "reason_before_execution": reason, "difference": difference, "conclusion": conclusion,
              "next_action": next_action, "auto_semantic_score": None,
              "ownership": "本人提出假设、输入参数和复盘文字；实现代码由AI辅助，不等于本人独立编码"}
    destination = ROOT / "runs" / (time.strftime("experiment_%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8])
    write_json(destination / "我的小实验.json", record)
    markdown = f"""# 我的对照小实验

- 案例：{case['name']}
- 执行前假设：{hypothesis}
- 本人修改：{key}={value}
- 修改依据：{reason}
- 原运行：{first}
- 修改后运行：{second}
- 实际差异：{json.dumps(difference, ensure_ascii=False)}
- 本人结论：{conclusion}
- 恢复与停止条件：{next_action}

记录的是本人真实输入，没有自动给语义理解打分。执行使用离线规则控制器和历史工具，不代表真实模型自主能力或预测性能提升。
"""
    (destination / "我的小实验.md").write_text(markdown, encoding="utf-8")
    print("实操记录：", destination / "我的小实验.md")
    return 0


if __name__ == "__main__":
    if "--offline" in sys.argv:
        sys.argv.remove("--offline")
    from 准备公开样例 import prepare
    prepare()
    raise SystemExit(main())
