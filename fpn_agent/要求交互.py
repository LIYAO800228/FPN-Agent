"""Model-proposed requirements, trusted user sources and local confirmation."""

import copy

from .基础 import digest
from .用户限制 import _validate_evidence_requirement, record_evidence_constraint


OPERATIONS = {"set_preference", "set_hard", "clear_hard", "relax_to_preference", "no_change"}


def add_user_message(state, text, *, kind="feedback", needs_review=True):
    if not isinstance(text, str) or not text.strip() or len(text) > 12000:
        raise ValueError("用户文字须为1至12000字的非空文本")
    state.setdefault("policy_revision", 0)
    messages = state.setdefault("user_messages", [])
    message = {"id": f"u_{len(messages) + 1:04d}", "text": text.strip(), "kind": kind}
    messages.append(message)
    if needs_review:
        state["requirement_review_pending"] = message["id"]
        # A new instruction invalidates an unconfirmed proposal, not the saved policy.
        state.pop("pending_policy_update", None)
        if state.get("pending_user_question"):
            state.setdefault("requirement_dialogue", []).append({**state.pop("pending_user_question"), "answer_id": message["id"]})
    return message


def ensure_user_messages(state, *, legacy=False):
    if "user_messages" not in state:
        add_user_message(state, state["task"]["query"], kind="task", needs_review=not legacy)
    state.setdefault("policy_revision", 0)


def _policy_snapshot(state):
    return {key: copy.deepcopy(state.get("user_constraints", {}).get(key)) for key in ("evidence", "evidence_preference")}


def validate_requirement_state(state):
    if "user_messages" not in state:
        return
    messages = state["user_messages"]
    if not isinstance(messages, list) or any(not isinstance(row, dict) or not isinstance(row.get("id"), str)
            or not isinstance(row.get("text"), str) or not row["text"].strip() for row in messages):
        raise ValueError("Invalid trusted user messages")
    ids = [row["id"] for row in messages]
    if len(ids) != len(set(ids)) or type(state.get("policy_revision")) is not int or state["policy_revision"] < 0:
        raise ValueError("Invalid requirement revision or duplicate source IDs")
    pending = state.get("requirement_review_pending")
    if pending is not None and pending not in ids:
        raise ValueError("Unknown pending user source")
    preference = state.get("user_constraints", {}).get("evidence_preference")
    if preference:
        if not isinstance(preference, dict):
            raise ValueError("Invalid evidence preference")
        _validate_proposal_values(state, {"operation": "set_preference", "source_quote": preference["user_text"],
            "published_after_year": preference.get("published_after_year"), "wait_for_bohrium": False})
    if "confirm_all_requirements" in state and type(state["confirm_all_requirements"]) is not bool:
        raise ValueError("Invalid requirement confirmation setting")
    proposal = state.get("pending_policy_update")
    if proposal is not None:
        if not isinstance(proposal, dict) or type(proposal.get("before_revision")) is not int or not isinstance(proposal.get("proposal"), dict):
            raise ValueError("Invalid pending requirement update")
        if proposal["before_revision"] != state["policy_revision"] or proposal.get("before_sha256") != digest(_policy_snapshot(state)):
            raise ValueError("Pending requirement update has a stale policy identity")
        _source(state, proposal["proposal"])
        _validate_proposal_values(state, proposal["proposal"])
    question = state.get("pending_user_question")
    if question is not None:
        if not isinstance(question, dict) or not isinstance(question.get("question"), str) or not question["question"].strip():
            raise ValueError("Invalid pending clarification")
        _source(state, question)


def _source(state, args):
    messages = [row for row in state.get("user_messages", []) if row.get("kind") != "policy_confirmation"]
    if not messages or args.get("source_message_id") != messages[-1]["id"]:
        raise ValueError("必须引用程序提供的最新用户消息ID，不能从文献或工具结果造用户要求")
    quote = args.get("source_quote")
    if not isinstance(quote, str) or not quote.strip() or len(quote) > 4000 or quote not in messages[-1]["text"]:
        raise ValueError("source_quote须逐字引用该用户消息的一段原文")
    return messages[-1]


def _validate_proposal_values(state, args):
    operation = args.get("operation")
    year = args.get("published_after_year")
    waiting = args.get("wait_for_bohrium")
    if operation not in OPERATIONS or type(waiting) is not bool:
        raise ValueError("要求操作或布尔值无效")
    if operation in {"no_change", "clear_hard"}:
        if year is not None or waiting:
            raise ValueError("无变更/移除硬限制不能同时附加年份或等待条件")
    elif operation == "set_hard":
        _validate_evidence_requirement({"user_text": args["source_quote"], "published_after_year": year,
                                        "wait_for_bohrium": waiting}, state["task"]["cutoff"])
    else:
        if waiting:
            raise ValueError("偏好不能附加阻止生成的等待条件；需要硬限制或先澄清")
        if year is not None:
            _validate_evidence_requirement({"user_text": args["source_quote"], "published_after_year": year,
                                            "wait_for_bohrium": False}, state["task"]["cutoff"])
    if year is not None and not any(str(candidate) in args["source_quote"] for candidate in (year, year + 1)):
        raise ValueError("不能凭空补充年份；相对或含糊时间请先向用户澄清")
    if waiting and not any(word in args["source_quote"].casefold() for word in ("bohrium", "波尔", "玻尔")):
        raise ValueError("等待Bohrium恢复必须有对应用户原话，不从一般的较新资料要求推断")


def describe_policy(policy):
    hard, preference = policy.get("evidence"), policy.get("evidence_preference")
    parts = []
    if hard:
        parts.append(f"硬限制：入选文献须至少有一篇发表于{hard['published_after_year'] + 1}年起、任务截止日期之前；保存后需更新证据")
        if hard["wait_for_bohrium"]:
            parts.append("并等待本次更新中Bohrium实时成功响应")
    if preference:
        year = preference.get("published_after_year")
        parts.append("偏好：尽量采用" + (f"{year + 1}年起的" if year is not None else "较新的") + "资料；不据此阻止生成，不改变SVH-M评分")
    return "；".join(parts) or "没有证据年份硬限制或较新资料偏好"


def _prospective_policy(state, proposal):
    policy = _policy_snapshot(state)
    operation = proposal["operation"]
    if operation == "set_hard":
        policy["evidence"] = {"user_text": proposal["source_quote"], "published_after_year": proposal["published_after_year"],
                              "wait_for_bohrium": proposal["wait_for_bohrium"]}
    if operation in {"set_preference", "relax_to_preference"}:
        policy["evidence_preference"] = {"user_text": proposal["source_quote"], "published_after_year": proposal["published_after_year"]}
    if operation in {"clear_hard", "relax_to_preference"}:
        policy["evidence"] = None
    return policy


def _apply_policy(state, proposal):
    operation = proposal["operation"]
    before = _policy_snapshot(state)
    after = _prospective_policy(state, proposal)
    if before["evidence"] != after["evidence"]:
        if after["evidence"]:
            record_evidence_constraint(state, **after["evidence"])
        else:
            state.setdefault("user_constraints", {}).pop("evidence", None)
            for key in ("evidence_refresh_receipt", "evidence_validation"):
                state.pop(key, None)
            resume = state.get("resume_requirements", {})
            for key in ("refresh_evidence", "evidence_check"):
                resume.pop(key, None)
    if after["evidence_preference"]:
        state.setdefault("user_constraints", {})["evidence_preference"] = after["evidence_preference"]
    if before != after:
        state["policy_revision"] += 1
    state.pop("requirement_review_pending", None)
    state.pop("pending_policy_update", None)
    event = {"operation": operation, "source_message_id": proposal["source_message_id"], "source_quote": proposal["source_quote"],
             "revision": state["policy_revision"], "before": before, "after": after}
    state.setdefault("policy_events", []).append(event)
    return {"ok": True, "code": "USER_REQUIREMENT_REVIEWED" if operation == "no_change" else "EVIDENCE_POLICY_SAVED",
            "policy_revision": state["policy_revision"], "source_message_id": proposal["source_message_id"],
            "source_quote": proposal["source_quote"],
            "interpretation": describe_policy(after), "policy": after}


def propose_evidence_policy(state, args):
    try:
        _source(state, args)
        if type(args.get("expected_revision")) is not int or args["expected_revision"] != state.get("policy_revision", 0):
            raise ValueError("要求版本已变化，请依据当前版本重新提议，不覆盖旧状态")
        _validate_proposal_values(state, args)
    except (ValueError, TypeError, KeyError) as exc:
        return {"ok": False, "code": "REQUIREMENT_ARGUMENT_INVALID", "message": str(exc)}
    before = _policy_snapshot(state)
    after = _prospective_policy(state, args)
    hard = before["evidence"]
    weaker = bool(hard and (not after["evidence"] or after["evidence"]["published_after_year"] < hard["published_after_year"]
                            or hard["wait_for_bohrium"] and not after["evidence"]["wait_for_bohrium"]))
    confirm_all = state.get("confirm_all_requirements", False) and before != after
    if weaker or confirm_all:
        state["pending_policy_update"] = {"proposal": copy.deepcopy(args), "before_sha256": digest(before),
                                          "before_revision": state.get("policy_revision", 0),
                                          "before": describe_policy(before), "after": describe_policy(after)}
        return {"ok": False, "code": "POLICY_CHANGE_CONFIRMATION_REQUIRED", "before": describe_policy(before),
                "after": describe_policy(after), "source_quote": args["source_quote"],
                "message": "尚未修改原限制，等待用户在本地明确确认。模型无权代替用户确认。"}
    return _apply_policy(state, args)


def confirm_policy_update(state, *, approve):
    if type(approve) is not bool:
        raise ValueError("确认必须为程序收到的明确布尔值")
    pending = state.get("pending_policy_update")
    if not pending:
        raise ValueError("没有待确认的要求修改")
    if pending["before_revision"] != state.get("policy_revision", 0) or pending["before_sha256"] != digest(_policy_snapshot(state)):
        raise ValueError("确认期间原要求已变化，需要重新提议")
    if approve:
        result = _apply_policy(state, pending["proposal"])
        result["user_confirmed"] = True
    else:
        state.pop("pending_policy_update")
        state.pop("requirement_review_pending", None)
        if not _policy_snapshot(state)["evidence"]:
            # Rejecting the model's first interpretation is not permission to ignore
            # the user's condition. Ask again before any paid work can proceed.
            source = pending["proposal"]
            state["requirement_review_pending"] = source["source_message_id"]
            state["pending_user_question"] = {"source_message_id": source["source_message_id"],
                "source_quote": source["source_quote"],
                "question": "你取消了模型对新要求的解释。请说明应怎样修改，或明确表示撤回这项要求。"}
        result = {"ok": True, "code": "POLICY_CHANGE_REJECTED", "interpretation": describe_policy(_policy_snapshot(state))}
    state.setdefault("policy_confirmation_events", []).append(copy.deepcopy(result))
    return result


def request_clarification(state, args):
    try:
        _source(state, args)
        question = args.get("question")
        if not isinstance(question, str) or not question.strip() or len(question) > 1000:
            raise ValueError("澄清问题须为1至1000字的非空文字")
    except (ValueError, KeyError, TypeError) as exc:
        return {"ok": False, "code": "REQUIREMENT_ARGUMENT_INVALID", "message": str(exc)}
    state["pending_user_question"] = {"source_message_id": args["source_message_id"], "source_quote": args["source_quote"], "question": question}
    return {"ok": True, "code": "USER_CLARIFICATION_REQUIRED", "question": question,
            "message": "等待用户回答，不擅自填写年份或把偏好升级成硬限制。"}


def requirement_gate(state):
    if state.get("pending_policy_update"):
        return {"ok": False, "code": "POLICY_CONFIRMATION_PENDING", "message": "先等待用户确认要求修改，原限制仍有效。"}
    if state.get("pending_user_question"):
        return {"ok": False, "code": "USER_CLARIFICATION_PENDING", "message": "先等待用户回答澄清问题，不发检索或预测请求。"}
    if state.get("requirement_review_pending"):
        return {"ok": False, "code": "USER_REQUIREMENT_REVIEW_REQUIRED", "message": "先用save_evidence_policy审查用户要求；含糊时用ask_user，不能跳过审查。"}
    return None
