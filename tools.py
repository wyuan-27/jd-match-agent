# -*- coding: utf-8 -*-
"""四个工具（Agent 的 Tool Use 层）。

- parse_jd          : JD 文本 -> 结构化 JD（LLM 优先，失败降级规则，结果合并）
- load_resume       : 简历 JSON -> Resume
- score_match       : JD + 简历 -> 匹配分 / 硬性判定 / 缺口清单
- save_application  : 写操作，幂等落库 + 30 天去重

TOOL_SPECS 是给 Function Calling 用的 JSON Schema，同一份实现在两条路径上复用。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import config
import skills as skill_lib
import store
from llm import LLMClient
from schema import Availability, GapItem, GapStatus, JD, MatchResult, Resume

# ---------------------------------------------------------------- 工具声明

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "parse_jd",
            "description": "把一段岗位描述文本解析为结构化字段（公司、届别、每周天数、最短月数、技能）",
            "parameters": {
                "type": "object",
                "properties": {
                    "raw_text": {"type": "string", "description": "JD 原文"},
                    "source_hint": {"type": "string", "description": "来源提示，例如文件名"},
                },
                "required": ["raw_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "load_resume",
            "description": "加载并结构化候选人简历",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "简历 JSON 路径"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "score_match",
            "description": "按硬性条件与技能覆盖度计算匹配分，输出缺口清单",
            "parameters": {
                "type": "object",
                "properties": {"jd": {"type": "object"}, "resume": {"type": "object"}},
                "required": ["jd", "resume"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_application",
            "description": "写入投递建议记录（写操作，幂等，30 天内同岗位去重）",
            "parameters": {
                "type": "object",
                "properties": {
                    "company": {"type": "string"},
                    "title": {"type": "string"},
                    "city": {"type": "string"},
                    "score": {"type": "integer"},
                    "status": {"type": "string", "enum": ["suggested", "applied", "rejected", "interview"]},
                },
                "required": ["company", "title", "score"],
            },
        },
    },
]

# ---------------------------------------------------------------- 规则抽取

CITIES = [
    "北京", "上海", "广州", "深圳", "杭州", "南京", "成都", "武汉", "西安",
    "郑州", "苏州", "合肥", "长沙", "厦门", "青岛", "天津", "重庆", "无锡",
    "远程", "全国",
]

DEGREES = ["博士", "硕士", "研究生", "本科", "大专"]


def _find_days(text: str) -> int | None:
    for pat in (
        r"每周[^，。；\n]{0,5}(\d)\s*天",
        r"一周\s*(\d)\s*天",
        r"(\d)\s*天\s*/\s*周",
        r"每周\s*(?:至少|不少于|不低于)?\s*(\d)\s*天",
    ):
        m = re.search(pat, text)
        if m:
            val = int(m.group(1))
            if 1 <= val <= 7:
                return val
    return None


def _find_months(text: str) -> int | None:
    m = re.search(r"(\d+)\s*[-~—–至到]\s*(\d+)\s*个月", text)
    if m:
        return int(m.group(1))
    m = re.search(r"(?:连续|至少|不少于|实习期|实习)[^，。；\n]{0,4}(\d+)\s*个月", text)
    if m:
        return int(m.group(1))
    m = re.search(r"(\d+)\s*个月(?:以上|及以上|起)?", text)
    if m:
        return int(m.group(1))
    return None


def _find_grad_years(text: str) -> list[int]:
    years: list[int] = []
    for pat in (r"(20\d{2})\s*届", r"(20\d{2})\s*年\s*(?:毕业|应届)", r"毕业时间[:：]?\s*(20\d{2})"):
        years += [int(y) for y in re.findall(pat, text)]
    return sorted(set(years))


def _find_degree(text: str) -> str | None:
    for d in DEGREES:
        if d in text:
            return "硕士" if d == "研究生" else d
    return None


def _find_company(text: str, hint: str) -> str:
    m = re.search(r"公司[:：]\s*([^\n｜|]{2,24})", text)
    if m:
        return m.group(1).strip()
    m = re.search(r"【([^】]{2,20})】", text)
    if m:
        return m.group(1).strip()
    if hint:
        stem = Path(hint).stem
        for sep in ("_", "-", " "):
            if sep in stem:
                return stem.split(sep)[1].strip() if stem.split(sep)[0].isdigit() else stem.split(sep)[0].strip()
        return stem
    return "未知公司"


def _find_title(text: str, hint: str) -> str:
    m = re.search(r"(?:岗位|职位)[:：]\s*([^\n｜|]{2,40})", text)
    if m:
        return m.group(1).strip()
    m = re.search(r"([\u4e00-\u9fa5A-Za-z0-9 /+]{2,30}实习生)", text)
    if m:
        return m.group(1).strip()
    return Path(hint).stem if hint else "未知岗位"


def parse_jd_rule(raw_text: str, source_hint: str = "") -> JD:
    text = raw_text or ""
    flat = text.replace("\n", " ")
    city = [c for c in CITIES if c in flat]
    return JD(
        company=_find_company(text, source_hint),
        title=_find_title(text, source_hint),
        city=city,
        grad_year=_find_grad_years(flat),
        days_per_week=_find_days(flat),
        min_months=_find_months(flat),
        degree=_find_degree(flat),
        skills=skill_lib.extract_skills(flat),
        responsibilities=[ln.strip(" ·-•\t") for ln in text.splitlines() if len(ln.strip()) > 8][:6],
        raw_text=text,
        parse_mode="rule",
    )


_JD_SYSTEM = """你是招聘 JD 结构化抽取器。只输出 JSON，不要解释。
字段：
company, title, city(数组), grad_year(整数数组,如[2027]), days_per_week(整数或null),
min_months(整数或null,表示最短连续实习月数), degree(本科/硕士/null), skills(中文技能关键词数组)。
找不到的字段用 null 或空数组，绝对不要编造。"""

_JD_USER = """从下面 JD 中抽取字段，skills 用中文或通用英文技术名词（如 LangGraph、MCP、PyTorch、Docker）。

<JD>
{text}
</JD>"""


def _confidence(jd: JD) -> float:
    score = 0.30
    if jd.grad_year:
        score += 0.15
    if jd.days_per_week:
        score += 0.12
    if jd.min_months is not None:
        score += 0.15
    if jd.city:
        score += 0.10
    if len(jd.skills) >= 4:
        score += 0.15
    elif jd.skills:
        score += 0.08
    if jd.parse_mode == "merged":
        score += 0.05
    return round(min(score, 0.98), 2)


def parse_jd(raw_text: str, source_hint: str = "", llm: LLMClient | None = None) -> JD:
    """JD 解析主入口：LLM 优先，失败降级规则，两条结果做字段级合并。"""
    rule_jd = parse_jd_rule(raw_text, source_hint)
    if llm is None or not llm.available:
        rule_jd.confidence = _confidence(rule_jd)
        return rule_jd

    try:
        data = llm.chat_json(_JD_SYSTEM, _JD_USER.format(text=raw_text[:6000]))
        llm_jd = JD(
            company=(data.get("company") or "").strip(),
            title=(data.get("title") or "").strip(),
            city=[str(c) for c in (data.get("city") or []) if c],
            grad_year=data.get("grad_year") or [],
            days_per_week=data.get("days_per_week"),
            min_months=data.get("min_months"),
            degree=data.get("degree"),
            skills=[],
            raw_text=raw_text,
            parse_mode="merged",
        )
        # LLM 的 skills 是自由文本，同样过一遍归一化；再与规则侧取并集
        llm_skills = skill_lib.extract_skills(" ".join(str(s) for s in (data.get("skills") or [])))
        merged_skills = sorted(
            set(llm_skills) | set(rule_jd.skills), key=lambda k: (-skill_lib.weight_of(k), k)
        )
        merged = JD(
            company=llm_jd.company or rule_jd.company,
            title=llm_jd.title or rule_jd.title,
            city=llm_jd.city or rule_jd.city,
            grad_year=llm_jd.grad_year or rule_jd.grad_year,
            days_per_week=llm_jd.days_per_week or rule_jd.days_per_week,
            min_months=llm_jd.min_months if llm_jd.min_months is not None else rule_jd.min_months,
            degree=llm_jd.degree or rule_jd.degree,
            skills=merged_skills,
            responsibilities=rule_jd.responsibilities,
            raw_text=raw_text,
            parse_mode="merged",
            confidence=0.0,
        )
        merged.confidence = _confidence(merged)
        return merged
    except Exception:
        # 抽取失败 -> 用规则结果兜底，不中断整条链路
        rule_jd.confidence = _confidence(rule_jd)
        return rule_jd


# ---------------------------------------------------------------- 简历

def load_resume(path: str | Path = config.RESUME_PATH) -> Resume:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return Resume(**data)


# ---------------------------------------------------------------- 打分

SUGGESTIONS: dict[str, str] = {
    "langgraph": "把 EduRAG 的两级分流改成 LangGraph 状态机：条件边 + checkpointer 做多轮记忆",
    "mcp": "用 mcp SDK 把知识库检索包成 MCP Server，任意 MCP 客户端可直接调用",
    "function_calling": "把 BM25 / 向量检索 / Rerank / 缓存 封装成 4 个 tool schema，让模型自主选工具",
    "pytorch": "简历必须出现 PyTorch —— LLaMA-Factory 微调 LoRA 就是 PyTorch 生态，补一句即可",
    "lora": "用 LLaMA-Factory + Qwen2.5-7B 做 LoRA 意图分流，单卡一天可完成",
    "sft": "构造 500-1000 条指令数据做 SFT，与 LoRA 一起写进项目",
    "docker": "Dockerfile + docker-compose 拉起 FastAPI + Milvus + Redis + MySQL，两天可交付",
    "multi_agent": "加一个 Critic 节点做答案校验，形成 Generator + Critic 双 Agent 结构",
    "memory": "把最近 5 轮上下文升级为短期对话记忆 + Milvus 长期用户画像",
    "evaluation": "补 Agent 维度评测：任务完成率、工具选择准确率、单会话 Token 成本",
    "k8s": "优先级低，Docker 之上再补 K8s 编排即可",
    "agent": "把项目叙述从「检索问答」改成「Agent 编排」，强调决策与工具调用",
    "react_loop": "在 Agent 循环里显式写出 Reason → Act → Observe 三步",
    "planning": "把查询复杂度路由改写为 Plan-and-Execute 两阶段",
}


def _evidence(resume: Resume, key: str) -> str:
    """从简历原文里找出该技能的证据片段，报告里可追溯。"""
    aliases = skill_lib.CANON[key][1]
    for line in resume.searchable_text().splitlines():
        low = line.lower()
        for alias in aliases:
            if alias.lower() in low:
                return line.strip()[:80]
    return ""


def score_match(jd: JD, resume: Resume, months_override: int | None = None) -> MatchResult:
    avail = resume.availability
    months = months_override if months_override is not None else avail.max_consecutive_months

    failures: list[str] = []
    gap_items: list[GapItem] = []

    # --- 硬性条件：任一不满足即封顶分数，避免"看起来匹配"
    if jd.grad_year:
        if resume.grad_year not in jd.grad_year:
            failures.append(
                f"届别不符：JD 要求 {jd.grad_year} 届，我是 {resume.grad_year} 届"
            )
            gap_items.append(
                GapItem(
                    dimension="届别",
                    requirement=f"{jd.grad_year} 届",
                    evidence=f"{resume.grad_year} 届",
                    status=GapStatus.MISS,
                    suggestion="优先投不限届别或接受提前批的岗位；把『可长期稳定出勤』写进简历首屏",
                )
            )
    if jd.min_months is not None and months < jd.min_months:
        failures.append(f"时长不足：JD 要求连续 {jd.min_months} 个月，我只能 {months} 个月")
        gap_items.append(
            GapItem(
                dimension="实习时长",
                requirement=f"连续 {jd.min_months} 个月",
                evidence=f"寒暑假集中，最多 {months} 个月",
                status=GapStatus.MISS,
                suggestion="这类岗位直接放弃；改投标注『寒假实习 / 暑期实习 / 可短期』的岗位",
            )
        )
    if jd.days_per_week and avail.days_per_week < jd.days_per_week:
        failures.append(f"出勤不足：JD 要求每周 {jd.days_per_week} 天，我只能 {avail.days_per_week} 天")
        gap_items.append(
            GapItem(
                dimension="每周出勤",
                requirement=f"每周 {jd.days_per_week} 天",
                evidence=f"每周 {avail.days_per_week} 天",
                status=GapStatus.MISS,
                suggestion="寒暑假可全职 5 天，简历上要写明『假期可全职』",
            )
        )
    if jd.city and not set(jd.city) & set(avail.cities):
        failures.append(f"城市不匹配：JD 在 {'/'.join(jd.city)}，我的可投城市不含此地")

    hard_dims = sum(
        1
        for cond in (bool(jd.grad_year), jd.min_months is not None, bool(jd.days_per_week), bool(jd.city))
        if cond
    ) or 1
    gate_score = max(0.0, 1 - len(failures) / hard_dims)

    # --- 技能覆盖：按权重加权，核心技能单独统计
    resume_skills = set(skill_lib.extract_skills(resume.searchable_text()))
    required = jd.skills
    total_w = sum(skill_lib.weight_of(k) for k in required) or 1
    hit_w = sum(skill_lib.weight_of(k) for k in required if k in resume_skills)
    coverage = hit_w / total_w

    core_required = [k for k in required if skill_lib.is_core(k)]
    core_hit = [k for k in core_required if k in resume_skills]
    core_score = len(core_hit) / len(core_required) if core_required else 1.0

    for key in required:
        hit = key in resume_skills
        gap_items.append(
            GapItem(
                dimension=skill_lib.label_of(key),
                requirement=skill_lib.label_of(key),
                evidence=_evidence(resume, key) if hit else "",
                status=GapStatus.HIT if hit else GapStatus.MISS,
                suggestion="" if hit else SUGGESTIONS.get(key, f"补一个能体现 {skill_lib.label_of(key)} 的最小实现"),
            )
        )

    # --- 结构性缺口：这两条在真实筛选中权重比技能还高
    if not resume.internships:
        gap_items.append(
            GapItem(
                dimension="实习经历",
                requirement="有相关实习或项目落地经验",
                evidence="无",
                status=GapStatus.MISS,
                suggestion="寒假优先换一段短期/远程实习，实习栏的分量高于任何一个个人项目",
            )
        )
    if not resume.links:
        gap_items.append(
            GapItem(
                dimension="可验证成果",
                requirement="GitHub / 在线 Demo / 技术博客",
                evidence="简历中无任何链接",
                status=GapStatus.MISS,
                suggestion="建 GitHub 仓库 + README 架构图 + 在线 Demo，链接放简历首屏",
            )
        )

    raw = 100 * (0.45 * coverage + 0.40 * gate_score + 0.15 * core_score)
    # 素材完整度扣分：没有实习、没有可点开的链接，都会压低实际回复率
    penalty = (0 if resume.internships else 4) + (0 if resume.links else 4)
    hard_pass = not failures
    score = round(raw) - penalty if hard_pass else min(round(raw * 0.75), 55)
    score = max(0, min(100, score))

    return MatchResult(
        score=int(score),
        hard_pass=hard_pass,
        hard_failures=failures,
        skill_coverage=round(coverage, 3),
        gaps=gap_items,
    )


# ---------------------------------------------------------------- 写操作

def save_application(
    company: str,
    title: str,
    city: str = "",
    score: int = 0,
    status: str = "suggested",
):
    """幂等 + 30 天去重。返回既有记录时 dedup_hit=True。"""
    existing = store.find_recent(company, title)
    if existing:
        existing.score = score
        return existing
    return store.upsert_application(company=company, title=title, city=city, score=score, status=status)
