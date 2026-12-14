# -*- coding: utf-8 -*-
"""LangGraph 的各个节点。

每个节点只做一件事，便于单测和替换：
parse -> validate -> resume -> score -> decide -> generate -> save
                     -> clarify（信息不足时）
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TypedDict

import config
import skills as skill_lib
import tools
from config import Settings
from llm import LLMClient
from schema import Decision, JD, MatchResult, Resume, Verdict


class State(TypedDict, total=False):
    raw_jd: str
    source_hint: str
    jd: JD
    resume: Resume
    match: MatchResult
    verdict: Verdict
    draft: str
    approval: str
    app: dict[str, Any]
    question: str
    log: list[str]


@dataclass
class Ctx:
    settings: Settings
    llm: LLMClient


def _log(state: State, msg: str) -> list[str]:
    return [*state.get("log", []), msg]


# ---------------------------------------------------------------- 节点

def parse_node(state: State, ctx: Ctx) -> dict:
    jd = tools.parse_jd(state["raw_jd"], state.get("source_hint", ""), ctx.llm)
    mode = "LLM+规则合并" if jd.parse_mode == "merged" else "纯规则"
    return {
        "jd": jd,
        "log": _log(state, f"解析完成（{mode}，置信度 {jd.confidence}）"),
    }


def validate_node(state: State, ctx: Ctx) -> dict:
    """校验抽取结果是否足以做硬性判定；不足则走澄清分支而不是硬猜。"""
    jd = state["jd"]
    missing = jd.key_conditions_missing
    low_conf = jd.confidence < 0.55
    if missing or low_conf:
        question = (
            "这版 JD 关键信息不完整（缺：" + "、".join(missing) + "），"
            "请补充：是否限定毕业届别？每周到岗几天？最短实习几个月？"
        )
        return {"question": question, "log": _log(state, "校验未通过 -> 走澄清分支")}
    return {"log": _log(state, "校验通过")}


def clarify_node(state: State, ctx: Ctx) -> dict:
    return {"log": _log(state, "已生成追问，等待人工补充 JD 信息")}


def resume_node(state: State, ctx: Ctx) -> dict:
    resume = tools.load_resume(config.RESUME_PATH)
    # 场景覆盖：把"可连续月数"按 scenario 覆盖，用于 what-if 对照
    resume.availability.max_consecutive_months = ctx.settings.months_override
    return {
        "resume": resume,
        "log": _log(state, f"简历载入：{resume.name} / {resume.grad_year} 届 / {ctx.settings.scenario_label}"),
    }


def score_node(state: State, ctx: Ctx) -> dict:
    match = tools.score_match(state["jd"], state["resume"], ctx.settings.months_override)
    return {
        "match": match,
        "log": _log(
            state,
            f"匹配分 {match.score}，技能覆盖 {match.skill_coverage:.0%}，"
            f"硬性{'通过' if match.hard_pass else '未通过'}",
        ),
    }


def decide_node(state: State, ctx: Ctx) -> dict:
    match = state["match"]
    failures = match.hard_failures
    only_grad = failures and all("届别" in f for f in failures)

    if not match.hard_pass:
        if only_grad:
            verdict = Verdict(
                decision=Decision.REVIEW,
                reason="仅届别不完全匹配，可尝试沟通（部分公司接受提前批）",
                priority=2,
            )
        else:
            verdict = Verdict(
                decision=Decision.SKIP,
                reason="硬性条件不满足：" + "；".join(failures),
                priority=3,
            )
    elif match.score >= config.APPLY_THRESHOLD:
        verdict = Verdict(decision=Decision.APPLY, reason="硬性通过且技能覆盖达标", priority=1)
    elif match.score >= config.REVIEW_THRESHOLD:
        verdict = Verdict(decision=Decision.REVIEW, reason="可投但需先补关键缺口", priority=2)
    else:
        verdict = Verdict(decision=Decision.SKIP, reason="技能覆盖过低，投入产出比差", priority=3)

    return {"verdict": verdict, "log": _log(state, f"决策：{verdict.decision.value}（{verdict.reason}）")}


_DRAFT_SYSTEM = """你是求职投递顾问。基于匹配结果写一段给候选人的投递建议，中文，不要客套。
结构：
1) 一句话结论（投/不投，为什么）
2) 优先在简历里强化的 2 条优势（必须来自 JD 要求且候选人已具备）
3) 必须先补的 2 条缺口（具体到做什么）
4) 一段 3 句话的自我介绍开场白（可直接发给 HR）
总长度不超过 350 字。"""


def _draft_template(jd: JD, match: MatchResult, verdict: Verdict) -> str:
    hits = [g.dimension for g in match.gaps if g.status.value == "hit"][:3]
    misses = [g.dimension for g in match.gaps if g.status.value == "miss"][:3]
    lines = [
        f"【{jd.company} · {jd.title}】匹配分 {match.score}，建议 {verdict.decision.value}",
        f"理由：{verdict.reason}",
        f"优先强调：{'、'.join(hits) if hits else '无'}",
        f"需要补：{'、'.join(misses) if misses else '无'}",
    ]
    if verdict.decision is not Decision.SKIP:
        lines.append(
            "开场白：您好，我是计算机专业本科生，做过一套 RAG 知识库问答系统，"
            "目前在做 Agent 编排方向的改造，希望申请贵司这个岗位，附件是简历。"
        )
    return "\n".join(lines)


def generate_node(state: State, ctx: Ctx) -> dict:
    jd, match, verdict = state["jd"], state["match"], state["verdict"]
    if not ctx.llm.available:
        return {"draft": _draft_template(jd, match, verdict), "log": _log(state, "生成投递建议（模板路径）")}

    gaps = "\n".join(
        f"- {g.dimension}: {g.status.value} {g.suggestion}".strip() for g in match.gaps[:14]
    )
    user = (
        f"岗位：{jd.company} - {jd.title}（{jd.city}）\n"
        f"硬性要求：届别 {jd.grad_year}，每周 {jd.days_per_week} 天，最短 {jd.min_months} 个月\n"
        f"硬性判定：{'通过' if match.hard_pass else '不通过：' + '；'.join(match.hard_failures)}\n"
        f"匹配分：{match.score}，技能覆盖 {match.skill_coverage:.0%}\n"
        f"缺口清单：\n{gaps}"
    )
    try:
        draft = ctx.llm.chat_text(_DRAFT_SYSTEM, user)
        return {"draft": draft, "log": _log(state, "生成投递建议（LLM 路径）")}
    except Exception:
        return {"draft": _draft_template(jd, match, verdict), "log": _log(state, "LLM 生成失败，降级模板")}


def save_node(state: State, ctx: Ctx) -> dict:
    jd, match, verdict = state["jd"], state["match"], state["verdict"]
    app = tools.save_application(
        company=jd.company,
        title=jd.title,
        city="/".join(jd.city),
        score=match.score,
        status=verdict.decision.value,
    )
    tag = "（30 天内已记录，去重命中）" if app.dedup_hit else ""
    return {
        "app": app.model_dump(),
        "log": _log(state, f"落库 {app.app_id}{tag}"),
    }


# ---------------------------------------------------------------- 路由

def route_after_validate(state: State) -> str:
    return "clarify" if state.get("question") else "resume"


def route_after_decide(state: State) -> str:
    return "generate"


def route_after_generate(state: State) -> str:
    """放弃的岗位只出结论不入库，避免投递表被无效记录淹没。"""
    return "end" if state["verdict"].decision is Decision.SKIP else "save"
