from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PATTERNS = {
    "private_key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "provider_key": re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b"),
    "github_token": re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{25,})\b"),
    "aws_key": re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    "local_absolute_path": re.compile(r"[A-Z]:[\\/](?:Users|RAG|FPN-Agent)[\\/]", re.I),
}


def check():
    result = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True)
    paths = [name for name in result.stdout.decode("utf-8").split("\0") if name]
    issues = []
    for name in paths:
        path = Path(name)
        if path.parts[0] in {"data", "runs", "reports", "external", ".venv"}:
            issues.append((name, "private_directory"))
        if path.name.startswith(".env") and path.name != ".env.example":
            issues.append((name, "environment_file"))
        if path.suffix.lower() in {".sqlite", ".db", ".pkl", ".pickle", ".faiss", ".pem", ".key"}:
            issues.append((name, "private_artifact"))
        if name.startswith("examples/协议样例/"):
            issues.append((name, "generated_local_fixture"))
        content = (ROOT / name).read_text(encoding="utf-8")
        for category, pattern in PATTERNS.items():
            if pattern.search(content):
                issues.append((name, category))
    return paths, issues


def main():
    parser = argparse.ArgumentParser(description="检查Git已跟踪文件，不输出疑似密钥内容；不是完整安全审计")
    parser.parse_args()
    paths, issues = check()
    if not paths:
        raise SystemExit("没有已跟踪文件，无法完成发布检查。")
    if issues:
        for name, category in issues:
            print(category + ": " + name)
        raise SystemExit(1)
    print(f"已检查{len(paths)}个公开文件：未发现所列密钥特征、私有数据目录或研究环境绝对路径。")


if __name__ == "__main__":
    main()
