import argparse
import json
import sys

sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding="utf-8")
from fpn_agent.展示 import compare

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="修改一个条件重跑后，对比真实运行状态与调用次数")
    parser.add_argument("first")
    parser.add_argument("second")
    args = parser.parse_args()
    print(json.dumps(compare(args.first, args.second), ensure_ascii=False, indent=2))
