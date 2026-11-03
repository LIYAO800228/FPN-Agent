from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path

from fpn_agent.基础 import ROOT, digest, evidence_hash, read_json, write_json
from fpn_agent.缓存 import Cache
from fpn_agent.控制器 import ReplayController
from fpn_agent.运行器 import new_state, save_checkpoint

FIXTURE_ID = "synthetic-public-demo-v1"
SOURCE_IDENTITY = {"fixture": FIXTURE_ID}


def build_snapshot():
    task = {"query": "请用合成样例演示空芯光纤领域2027年科研热点预测流程。",
            "cutoff": "2026-10-22", "start_year": 2027, "years": 1, "top_k": 5}
    papers = []
    for layer, count, start in (("foundational", 3, 1960), ("developmental", 13, 2007),
                                ("cutting_edge", 19, 2020)):
        for index in range(count):
            year = start + index % 6
            title = f"Synthetic hollow core fiber {layer} example {index + 1}"
            text = (title if not papers else "Synthetic demonstration abstract, not an actual publication. "
                    "Hollow core fiber, transmission, sensing, and experimental comparison. " * 4)
            papers.append({"id": f"synthetic_{len(papers):03d}", "layer": layer,
                           "title": title, "text": text,
                           "metadata": {"title": title, "year": year,
                                        "publication_date": f"{year}-06-01", "source": "synthetic_demo",
                                        "ranking_score": 0.5, "triage_tag": "DEMO", "synthetic": True}})
    predictions = {"2027": [{"core_technology": f"Synthetic demonstration technology {index + 1}",
                             "relation_function": "illustrates a hypothetical relationship",
                             "application_target": "demo only; not a scientific finding"}
                            for index in range(5)]}
    snapshot = {"schema": "fpn_agent_snapshot_v1", "synthetic": True,
                "task": task, "papers": papers, "predictions": predictions,
                "source": {"path": "generated://synthetic-public-demo-v1", "run_id": FIXTURE_ID,
                           "sha256": digest({"task": task, "papers": papers}), "original_trace_id": None},
                "evidence_hash": evidence_hash(papers), "task_hash": digest(task),
                "boundary": "Entirely synthetic test fixture; no real papers, API results, or GT."}
    snapshot["snapshot_hash"] = digest(snapshot)
    return snapshot


def prepare():
    for name in ("runs", "reports", "data/cache", "examples/协议样例"):
        (ROOT / name).mkdir(parents=True, exist_ok=True)
    snapshot = build_snapshot()
    cache_path = ROOT / "data/cache/hcf_snapshot.json"
    if cache_path.exists() and not read_json(cache_path).get("synthetic"):
        raise ValueError("目标位置已有非合成快照；不覆盖用户数据。请使用独立克隆目录。")
    write_json(cache_path, snapshot)
    cache = Cache()
    fixture_dir = ROOT / "examples/协议样例"
    write_json(fixture_dir / "snapshot.json", snapshot)
    selected = {layer: [] for layer in ("foundational", "developmental", "cutting_edge")}
    for paper in snapshot["papers"]:
        selected[paper["layer"]].append({"id": paper["id"], "page_content": paper["text"],
                                          "metadata": paper["metadata"]})
    payload = {"task": snapshot["task"], "synthetic": True, "library": "main",
               "search_query": snapshot["task"]["query"], "context": "Synthetic evidence context only.",
               "selected": selected, "offline_docs": copy.deepcopy([r for rows in selected.values() for r in rows]),
               "candidate_count": 35, "debug": {"structure_used": {"long": 3, "mid": 13, "short": 19}}, "missing_layers": [],
               "source_identity": SOURCE_IDENTITY, "index_identity": "synthetic-index",
               "index_path": "generated://synthetic-index", "online_enabled": False}
    for number in (1, 2):
        current = copy.deepcopy(payload)
        if number == 1:
            current["selected"]["cutting_edge"][-1]["id"] = "synthetic_previous_034"
        current["evidence_id"] = "ev_" + digest(current)[:24]
        write_json(fixture_dir / f"evidence_{number}.json", {"payload": current, "sha256": digest(current)})
    limits = read_json(ROOT / "configs/练习配置.json")
    state = new_state(cache, {"id": "synthetic_protocol", "fault": "none"}, limits, ReplayController())
    latest = read_json(fixture_dir / "evidence_2.json")["payload"]
    manifest = {"source_identity": SOURCE_IDENTITY, "bridge_config": read_json(ROOT / "configs/FPN桥接.json"),
                "method": "原FAISS+SVH-M", "gt_imported": False}
    state.update(run_id=FIXTURE_ID, synthetic=True, controller_mode="real_model_controller_fpn",
                 model_name="qwen3.8-flash", status="paused", real_tools=True, fpn_backend=True,
                 active_artifact=str(fixture_dir / "evidence_2.json"), active_evidence_id=latest["evidence_id"],
                 artifacts={latest["evidence_id"]: str(fixture_dir / "evidence_2.json")},
                 corpus_manifest_hash=digest(manifest), corpus_info={}, source_identity=SOURCE_IDENTITY,
                 allow_bohrium=True, searches=1,
                 discovered={p["id"]: {"id": p["id"], "title": p["title"], "year": p["metadata"]["year"],
                                       "layer": p["layer"], "source": "synthetic_demo"} for p in snapshot["papers"]},
                 read_ids=[], pending_rpc=None)
    save_checkpoint(fixture_dir, state)
    csv_path = ROOT / "examples/合成文献.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["title", "abstract", "year", "publication_date", "stratum"])
        writer.writeheader()
        writer.writerows({"title": p["title"], "abstract": p["text"], "year": p["metadata"]["year"],
                          "publication_date": p["metadata"]["publication_date"], "stratum": p["layer"]}
                         for p in snapshot["papers"])
    return snapshot


def main():
    parser = argparse.ArgumentParser(description="生成合成演示/测试数据；不读取真实论文或发起网络请求")
    parser.add_argument("--database", action="store_true", help="同时构建合成文献SQLite索引")
    parser.add_argument("--corpus", type=Path, help="改用你有权使用的CSV构建SQLite索引；不上传该数据")
    args = parser.parse_args()
    prepare()
    if args.database or args.corpus:
        from fpn_agent.文献工具 import DB_PATH, build_index
        if DB_PATH.exists():
            raise ValueError("索引已存在，不自动覆盖；请先自行备份并移走该索引。")
        source = args.corpus or ROOT / "examples/合成文献.csv"
        info = build_index(DB_PATH, [source], ROOT / "examples/no-extra-snapshot.json")
        print("已构建本地文献索引：", info["count"], "条；", "自有CSV" if args.corpus else "全部为合成文献")
    print("合成样例已准备。无模型、Embedding或Bohrium调用；不代表科研效果。")


if __name__ == "__main__":
    main()
