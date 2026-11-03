from datetime import date

from .基础 import digest


def _validate_evidence_requirement(requirement, cutoff):
    if not isinstance(requirement, dict):
        raise ValueError("Evidence requirement must be an object.")
    text = requirement.get("user_text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("User requirement text is required.")
    after_year = requirement.get("published_after_year")
    if type(after_year) is not int:
        raise ValueError("published_after_year类型错误：硬限制必须传JSON整数，不能传带引号的字符串、布尔值或null；"
                         f"当前收到{type(after_year).__name__}。只修正类型，不要为了修正类型而改变用户的年份含义。")
    if not 1 <= after_year < date.fromisoformat(cutoff).year:
        raise ValueError("The required publication range must precede the evidence cutoff.")
    if type(requirement.get("wait_for_bohrium")) is not bool:
        raise ValueError("wait_for_bohrium must be a boolean.")


def validate_user_constraints(state):
    """Accept old checkpoints; validate evidence requirements when present."""
    if "user_constraints" not in state:
        return
    constraints = state["user_constraints"]
    if not isinstance(constraints, dict):
        raise ValueError("user_constraints must be an object.")
    if "evidence" in constraints:
        _validate_evidence_requirement(constraints["evidence"], state["task"]["cutoff"])
        resume = state.get("resume_requirements")
        if not isinstance(resume, dict) or type(resume.get("refresh_evidence")) is not bool:
            raise ValueError("A boolean evidence refresh requirement is required.")
        if resume.get("evidence_check") not in {"pending", "passed", "failed"}:
            raise ValueError("Invalid evidence check status.")


def record_evidence_constraint(state, *, user_text, published_after_year, wait_for_bohrium=True):
    """Record an explicit requirement; do not change task, status or evidence."""
    requirement = {
        "user_text": user_text,
        "published_after_year": published_after_year,
        "wait_for_bohrium": wait_for_bohrium,
    }
    _validate_evidence_requirement(requirement, state["task"]["cutoff"])
    constraints = state.get("user_constraints", {})
    resume = state.get("resume_requirements", {})
    if not isinstance(constraints, dict) or not isinstance(resume, dict):
        raise ValueError("Saved requirements must be objects.")
    state["user_constraints"] = {**constraints, "evidence": requirement}
    state["resume_requirements"] = {
        **resume,
        "refresh_evidence": True,
        "evidence_check": "pending",
    }
    state.pop("evidence_refresh_receipt", None)
    state.pop("evidence_validation", None)
    return requirement


def evidence_requirement(state):
    return state.get("user_constraints", {}).get("evidence")


def record_evidence_refresh(state, payload):
    """Only the successful retrieval tool issues this receipt, not the model."""
    requirement = evidence_requirement(state)
    if requirement:
        state["evidence_refresh_receipt"] = {
            "requirement_sha256": digest(requirement), "task_sha256": digest(state["task"]),
            "evidence_id": payload["evidence_id"], "payload_sha256": digest(payload),
        }


def _publication_day(metadata):
    value = metadata.get("publication_date")
    year = metadata.get("year")
    parsed_year = None
    if type(year) is int or isinstance(year, str) and year.isascii() and year.isdigit():
        parsed_year = int(year)
    if parsed_year is not None and not 1 <= parsed_year <= 9999:
        parsed_year = None
    if value:
        try:
            day = date.fromisoformat(str(value)[:10])
        except ValueError:
            return None, parsed_year, False, True
        return day, day.year, parsed_year is not None and parsed_year != day.year, False
    return None, parsed_year, False, False


def evaluate_evidence(state, payload, *, stage, load_error=None):
    """Recompute eligibility from selected documents; never trust saved 'passed'."""
    requirement = evidence_requirement(state)
    if not requirement:
        return None
    validate_user_constraints(state)
    cutoff = date.fromisoformat(state["task"]["cutoff"])
    rows = [row for group in (payload or {}).get("selected", {}).values() for row in group]
    unique = {row["id"]: row for row in rows}
    recent, unknown, future, conflict = [], [], [], []
    for key, row in unique.items():
        day, year, inconsistent, invalid_date = _publication_day(row.get("metadata", {}))
        if inconsistent:
            conflict.append(key)
        elif day and day > cutoff or year is not None and year > cutoff.year:
            future.append(key)
        elif invalid_date or year is None or day is None and year == cutoff.year and cutoff != date(year, 12, 31):
            unknown.append(key)
        elif year > requirement["published_after_year"]:
            recent.append(key)
    expected_receipt = ({"requirement_sha256": digest(requirement), "task_sha256": digest(state["task"]),
                         "evidence_id": payload.get("evidence_id"), "payload_sha256": digest(payload)} if payload else None)
    refreshed = expected_receipt is not None and state.get("evidence_refresh_receipt") == expected_receipt
    online = (payload or {}).get("online_retrieval", {})
    online_ready = online.get("status") == "live_success"
    checks = {"evidence_readable": payload is not None and not load_error, "refreshed_for_requirement": refreshed,
              "has_recent_selected": bool(recent), "no_known_future_dates": not future,
              "no_conflicting_dates": not conflict,
              "bohrium_recovered": not requirement["wait_for_bohrium"] or online_ready}
    explanations = {
        "evidence_readable": "当前证据文件缺失或身份校验未通过，需要重新检索。",
        "refreshed_for_requirement": "尚未在保存本次用户限制后成功检索，不能直接使用旧批次。",
        "has_recent_selected": f"实际选入生成上下文的文献中，没有可确认发表于{requirement['published_after_year']}年之后、截止日期之前的文献。",
        "no_known_future_dates": "已选文献存在晚于证据截止日期的记录。",
        "no_conflicting_dates": "已选文献的年份和发表日期相互矛盾。",
        "bohrium_recovered": "用户要求等待Bohrium恢复；当前没有本次更新中实时成功响应的记录，缓存不证明当前服务可用。",
    }
    missing = [key for key, passed in checks.items() if not passed]
    result = {"ok": not missing, "code": "EVIDENCE_VALIDATED" if not missing else "EVIDENCE_REQUIREMENT_UNMET",
              "stage": stage, "evidence_id": (payload or {}).get("evidence_id"),
              "checks": checks, "missing_checks": missing, "messages": [explanations[key] for key in missing],
              "selected_count": len(unique), "recent_selected_count": len(recent), "unknown_date_count": len(unknown),
              "after_cutoff_count": len(future), "conflicting_date_count": len(conflict),
              "recent_paper_ids": recent, "online_status": online.get("status", "unverified"),
              "scope": "实际选入生成上下文的文献；至少有一篇较新文献是最低资格检查，不代表覆盖充分或预测正确。"}
    state["resume_requirements"].update(refresh_evidence=not refreshed, evidence_check="failed" if missing else "passed")
    state["evidence_validation"] = result
    return result
