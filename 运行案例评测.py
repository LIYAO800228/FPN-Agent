import sys

sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding="utf-8")
from fpn_agent.缓存 import Cache
from fpn_agent.评测 import evaluate

if __name__ == "__main__":
    directory, result = evaluate(Cache())
    print(f"行为案例通过：{result['passed']}/{result['cases']}；新增模型/Bohrium调用0。")
    print(directory / "评测结果.md")
    raise SystemExit(0 if result["passed"] == result["cases"] else 1)
