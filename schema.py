# -*- coding: utf-8 -*-
"""数据模型：JD、简历、匹配结果、决策、投递记录。

所有跨模块流转的数据都在这一个文件里定义，避免 dict 满天飞。
"""
from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------- JD

class JD(BaseModel):
    """结构化后的岗位描述。"""

    company: str = ""
    title: str = ""
    city: list[str] = Field(default_factory=list)
    grad_year: list[int] = Field(default_factory=list, description="要求毕业届别，如 [2027]")
    days_per_week: int | None = Field(default=None, description="每周到岗天数")
    min_months: int | None = Field(default=None, description="最短连续实习月数")
    degree: str | None = Field(default=None, description="本科/硕士/博士")
    skills: list[str] = Field(default_factory=list, description="归一化后的技能 key")
    responsibilities: list[str] = Field(default_factory=list)
    raw_text: str = ""
    parse_mode: Literal["llm", "rule", "merged"] = "rule"
    confidence: float = 0.0

    @field_validator("grad_year", mode="before")
    @classmethod
    def _clean_years(cls, v):
        if not v:
            return []
        out = []
        for item in v if isinstance(v, list) else [v]:
            s = str(item)
            digits = "".join(ch for ch in s if ch.isdigit())
            if len(digits) >= 4:
                out.append(int(digits[:4]))
        return out

    @property
    def key_conditions_missing(self) -> list[str]:
        """判断抽取结果是否"信息不足以做硬性判定"。

        注意：届别缺失不视为信息不足——大量 JD 写的是"届别不限"，
        缺失时的正确默认是"不限"，而不是"字段没抽到"。这两件事必须分开，
        否则会把自己不满足的岗位误判为"信息不全"。
        """
        miss = []
        if self.min_months is None:
            miss.append("最短实习月数")
        if self.days_per_week is None:
            miss.append("每周天数")
        return miss


# ---------------------------------------------------------------- 简历

class Availability(BaseModel):
    """可实习窗口——2028 届学生最容易被卡死的地方。"""

    seasons: list[str] = Field(default_factory=lambda: ["寒假", "暑假"])
    days_per_week: int = 5
    max_consecutive_months: int = 2
    cities: list[str] = Field(default_factory=list)


class Project(BaseModel):
    name: str
    role: str = ""
    period: str = ""
    stack: list[str] = Field(default_factory=list)
    highlights: list[str] = Field(default_factory=list)
    metrics: dict[str, str] = Field(default_factory=dict)


class Resume(BaseModel):
    name: str = ""
    school: str = ""
    degree: str = "本科"
    major: str = ""
    grad_year: int | None = None
    target_roles: list[str] = Field(default_factory=list)
    availability: Availability = Field(default_factory=Availability)
    skills: dict[str, list[str]] = Field(default_factory=dict)
    projects: list[Project] = Field(default_factory=list)
    internships: list[str] = Field(default_factory=list)
    awards: list[str] = Field(default_factory=list)
    certificates: list[str] = Field(default_factory=list)
    links: dict[str, str] = Field(default_factory=dict, description="github / blog / demo")

    def searchable_text(self) -> str:
        """把简历拼成一段可检索文本，用于技能命中与证据定位。"""
        parts: list[str] = [self.name, self.school, self.major, *self.target_roles]
        parts += self.flat_skills()
        for p in self.projects:
            parts += [p.name, p.role, *p.stack, *p.highlights, *p.metrics.values()]
        parts += self.internships + self.awards + self.certificates
        return "\n".join(parts)

    def flat_skills(self) -> list[str]:
        return [s for group in self.skills.values() for s in group]


# ---------------------------------------------------------------- 匹配

class GapStatus(str, Enum):
    HIT = "hit"
    PARTIAL = "partial"
    MISS = "miss"


class GapItem(BaseModel):
    dimension: str
    requirement: str
    evidence: str = ""
    status: GapStatus = GapStatus.MISS
    suggestion: str = ""


class MatchResult(BaseModel):
    score: int = 0
    hard_pass: bool = False
    hard_failures: list[str] = Field(default_factory=list)
    skill_coverage: float = 0.0
    gaps: list[GapItem] = Field(default_factory=list)

    def missing_skills(self) -> list[str]:
        return [g.dimension for g in self.gaps if g.status is GapStatus.MISS]


class Decision(str, Enum):
    APPLY = "apply"
    REVIEW = "review"
    SKIP = "skip"


class Verdict(BaseModel):
    decision: Decision = Decision.SKIP
    reason: str = ""
    priority: int = 99


# ---------------------------------------------------------------- 投递

class Application(BaseModel):
    app_id: str
    company: str
    title: str
    city: str = ""
    score: int = 0
    status: str = "suggested"
    created_at: str = ""
    dedup_hit: bool = False


class PipelineState(BaseModel):
    """跑完一条 JD 后的完整结果，供报告层使用。"""

    jd: JD
    match: MatchResult
    verdict: Verdict
    draft: str = ""
    application: Application | None = None
