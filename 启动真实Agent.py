from __future__ import annotations

import argparse
import sys

sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding="utf-8")
from fpn_agent.文献工具 import DB_PATH, build_index
from fpn_agent.真实运行 import make_controller, real_config, run_real


def main():
    parser = argparse.ArgumentParser(description="真实模型自主选择工具并执行，不是规则练习器")
    parser.add_argument("--query")
    parser.add_argument("--cutoff", default="2026-10-22")
    parser.add_argument("--year", type=int, default=2027)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--step", action="store_true", help="每个工具执行后可直接用自然语言补充要求；无需写假设或参数")
    parser.add_argument("--allow-model-api", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume")
    parser.add_argument("--message", help="附加自然语言要求或恢复时回答澄清；不改原task.query，由同一个Flash决定如何保存")
    parser.add_argument("--confirm-all-requirements", action="store_true", default=None, help="所有模型提出的条件变化均先由本人确认；默认仅放宽/取消硬限制须确认")
    parser.add_argument("--backend", choices=["fpn", "sqlite"], default="fpn", help="默认复用原FPN-RAG；sqlite仅保留历史原型")
    parser.add_argument("--allow-bohrium", action="store_true", help="原Bohrium路径；每轮最多1个新请求，不启用则明确仅离线")
    parser.add_argument("--cache-only-backend", action="store_true", help="调度Flash仍可真实调用；检索、Embedding、底层模型、Bohrium只读精确缓存，未命中就停止，并锁定本任务")
    parser.add_argument("--pause-after-tool", action="store_true", help="每次真实工具执行后保存暂停，便于从聊天中逐步接力，不自动确认要求修改")
    parser.add_argument("--evidence-after-year", type=int, help="明确限制：最终证据须包含此年之后、截止日期之前的文献；并须在保存限制后检索")
    parser.add_argument("--require-bohrium-recovery", action="store_true", help="与年份限制一起使用：须有保存限制后的Bohrium实时成功响应；缓存不能证明服务恢复")
    args = parser.parse_args()
    if args.require_bohrium_recovery and args.evidence_after_year is None:
        parser.error("--require-bohrium-recovery需与--evidence-after-year一起使用")
    constraint = None
    if args.evidence_after_year is not None:
        constraint = {"published_after_year": args.evidence_after_year, "wait_for_bohrium": args.require_bohrium_recovery,
                      "user_text": f"不接受仅{args.evidence_after_year}年及以前的文献，需重新检索并补充较新证据。" +
                                   ("等待Bohrium实时恢复。" if args.require_bohrium_recovery else "允许使用已确认缓存，不要求证明在线服务当前可用。")}
    config = real_config()
    print("模式：真实模型决策＋", "原FAISS/SVH-M/预测流程；当前最小版为单年5条ETP。" if args.backend == "fpn" else "历史SQLite文献原型。")
    print("模型：", config["AGENT_MODEL_NAME"], "；最多", args.max_steps, "次外层决策；底层Flash最多", 0 if args.cache_only_backend else 12,
          "次；Bohrium最多", 1 if args.allow_bohrium and args.backend == "fpn" and not args.cache_only_backend else 0, "个新请求。")
    if args.cache_only_backend:
        print("底层只读缓存已开启；未命中就停止，不新增Embedding/Bohrium/预测调用。")
    if args.dry_run:
        print("仅检查配置，不发送模型请求；Key未回显、未复制。")
        if args.backend == "fpn":
            from fpn_agent.FPN工具 import SCHEMAS
            print("已装配原生工具：", "、".join(row["function"]["name"] for row in SCHEMAS))
        return 0
    if not args.allow_model_api:
        parser.error("启动真实Agent需要--allow-model-api；双击开始真实Agent.bat会明确启用模型调用")
    if args.backend == "sqlite" and not DB_PATH.exists():
        parser.error("请先运行 python 准备公开样例.py --database，或用 --corpus 指定自有CSV；不会自动读取其他项目的数据")
    query = args.query
    if not query and not args.resume:
        default = "请预测空芯光纤领域2027年最可能出现的5个研究热点。"
        query = input("请输入任务，Enter使用默认空芯光纤任务：\n> ").strip() or default
    controller = make_controller(True, config=config, backend=args.backend)
    directory, summary = run_real(query or "恢复原任务", args.cutoff, args.year, controller=controller,
                                  steps=args.max_steps, step_mode=args.step or args.pause_after_tool, resume=args.resume, allow_bohrium=args.allow_bohrium,
                                  evidence_constraint=constraint, user_message=args.message,
                                  confirm_all_requirements=args.confirm_all_requirements, allow_backend_api=not args.cache_only_backend,
                                  input_fn=(lambda prompt: "暂停") if args.pause_after_tool else input)
    print("\n状态：", summary["status"], "；", summary["stop_reason"])
    print("新增模型请求：", summary["new_model_calls"], "；控制响应缓存：", summary["model_cache_hits"])
    print("本轮报告：", directory / "真实Agent报告.md")
    print("浏览器报告：", directory / "report.html")
    return 0 if summary["status"] in {"completed", "paused"} else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError) as exc:
        print("未启动：", exc)
        raise SystemExit(2)
