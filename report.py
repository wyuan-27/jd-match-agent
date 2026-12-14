# -*- coding: utf-8 -*-
"""报告生成：把一批 JD 的匹配结果聚合成一份"个人简历缺口报告"。

这份报告是这个项目的产出物本身——它比任何一个单条匹配结果都有说服力。
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime
from pathlib import Path

import config
from schema import Decision, GapStatus, JD, MatchResult, Verdict

_CN = {Decision.APPLY: "投", Decision.REVIEW: "观察", Decision.SKIP: "放弃"}
STRUCTURAL = {"实习经历", "可验证成果", "届别", "实习时长", "每周出勤"}


def _fmt_list(items: list, empty: str = "-") -> str:
    items = [str(i) for i in items if i]
    return "、".join(items) if items else empty


def _first_reason(verdict: Verdict, match: MatchResult) -> str:
    if match.hard_failures:
        return match.hard_failures[0].split("：")[0]
    return verdict.reason[:16]


def build_report(rows: list[dict], scenario_label: str, title: str = "个人简历缺口报告") -> str:
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    total = len(rows)
    passed = sum(1 for r in rows if r["match"].hard_pass)
    apply_n = sum(1 for r in rows if r["verdict"].decision is Decision.APPLY)
    review_n = sum(1 for r in rows if r["verdict"].decision is Decision.REVIEW)
    skip_n = sum(1 for r in rows if r["verdict"].decision is Decision.SKIP)

    lines = [
        f"# {title}",
        "",
        f"- 生成时间：{now}",
        f"- 实习窗口场景：**{scenario_label}**",
        f"- 样本量：{total} 条 JD ｜ 硬性通过 {passed} 条（{passed / total:.0%}）" if total else "- 样本量：0",
        f"- 决策分布：投 {apply_n} ｜ 观察 {review_n} ｜ 放弃 {skip_n}",
        "",
        "## 一、逐条判定",
        "",
        "| # | 公司 | 岗位 | 城市 | 届别 | 每周 | 月数 | 分数 | 决策 | 首因 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]

    for i, r in enumerate(rows, 1):
        jd: JD = r["jd"]
        match: MatchResult = r["match"]
        verdict: Verdict = r["verdict"]
        lines.append(
            "| {i} | {c} | {t} | {city} | {gy} | {d} | {m} | {s} | {dec} | {why} |".format(
                i=i,
                c=jd.company,
                t=jd.title[:18],
                city=_fmt_list(jd.city),
                gy=_fmt_list(jd.grad_year),
                d=jd.days_per_week or "-",
                m=jd.min_months or "-",
                s=match.score,
                dec=_CN[verdict.decision],
                why=_first_reason(verdict, match),
            )
        )

    # --- 硬性失败归因
    fail_counter: Counter[str] = Counter()
    for r in rows:
        for f in r["match"].hard_failures:
            fail_counter[f.split("：")[0]] += 1
    lines += ["", "## 二、硬性条件卡点", ""]
    if fail_counter:
        for name, n in fail_counter.most_common():
            lines.append(f"- **{name}**：{n} 条（占 {n / total:.0%}）")
    else:
        lines.append("- 无")

    # --- 技能缺口
    miss_counter: Counter[str] = Counter()
    hit_counter: Counter[str] = Counter()
    for r in rows:
        for g in r["match"].gaps:
            if g.status is GapStatus.MISS:
                miss_counter[g.dimension] += 1
            elif g.status is GapStatus.HIT:
                hit_counter[g.dimension] += 1
    lines += ["", "## 三、最常缺失的要求（含硬性条件与技能）", ""]
    if miss_counter:
        lines.append("| 能力 | 缺失条数 | 命中条数 | 建议动作 |")
        lines.append("|---|---|---|---|")
        suggestion_of = {}
        for r in rows:
            for g in r["match"].gaps:
                if g.status is GapStatus.MISS and g.suggestion:
                    suggestion_of.setdefault(g.dimension, g.suggestion)
        for name, n in miss_counter.most_common(15):
            lines.append(
                f"| {name} | {n} | {hit_counter.get(name, 0)} | {suggestion_of.get(name, '-')} |"
            )
    else:
        lines.append("- 无明显缺口")

    # --- 最优机会详情
    best = sorted(rows, key=lambda r: (-r["match"].score, r["verdict"].priority))[:1]
    if best:
        r = best[0]
        jd, match = r["jd"], r["match"]
        lines += [
            "",
            "## 四、当前最优机会",
            "",
            f"**{jd.company} · {jd.title}**（{'/'.join(jd.city) or '不限'}）— {match.score} 分 / {_CN[r['verdict'].decision]}",
            "",
            f"理由：{r['verdict'].reason}",
            "",
            "缺口清单：",
            "",
        ]
        for g in match.gaps:
            mark = "已具备" if g.status is GapStatus.HIT else "缺失"
            ev = f"（证据：{g.evidence}）" if g.evidence else ""
            lines.append(f"- [{mark}] {g.dimension}{ev}" + (f" → {g.suggestion}" if g.suggestion and g.status is GapStatus.MISS else ""))

    # --- 行动项
    lines += ["", "## 五、下一步动作（按性价比排序）", ""]
    actions: list[str] = []
    if fail_counter.get("实习时长"):
        actions.append(
            f"**时长卡点最致命**：{fail_counter['实习时长']} 条 JD 要求连续 3 个月以上，"
            "直接放弃这类岗位，改投『寒假实习 / 暑期实习 / 可短期』标注的岗位。"
        )
    if fail_counter.get("届别"):
        actions.append(
            f"**届别错配**：{fail_counter['届别']} 条限定其他届别。只投不限届别或明确接受提前批的岗位，"
            "并在简历首屏写『可长期稳定出勤』。"
        )
    for name, n in miss_counter.most_common(5):
        if name in STRUCTURAL:
            continue
        actions.append(f"补 **{name}**（{n} 条 JD 要求）")
    if miss_counter.get("可验证成果"):
        actions.append("**补 GitHub 仓库 + 在线 Demo**，链接放简历首屏——这是最低成本的信任建立")
    if miss_counter.get("实习经历"):
        actions.append("寒假优先换一段短期/远程实习；实习栏的分量高于任何个人项目")
    for i, a in enumerate(actions, 1):
        lines.append(f"{i}. {a}")

    return "\n".join(lines) + "\n"


def save_report(text: str, name: str = "report.md") -> Path:
    config.ensure_dirs()
    path = config.OUTPUT_DIR / name
    path.write_text(text, encoding="utf-8")
    return path


def compare_table(results: dict[str, list[dict]]) -> str:
    """多场景对照：同一个简历、同一批 JD，只改可实习月数。"""
    lines = ["", "场景对照（同一批 JD，仅改变『可连续实习月数』）", ""]
    header = f"{'场景':<22}{'硬性通过':>10}{'可投':>8}{'观察':>8}{'放弃':>8}{'平均分':>9}"
    lines.append(header)
    lines.append("-" * len(header))
    for label, rows in results.items():
        total = len(rows) or 1
        passed = sum(1 for r in rows if r["match"].hard_pass)
        apply_n = sum(1 for r in rows if r["verdict"].decision is Decision.APPLY)
        review_n = sum(1 for r in rows if r["verdict"].decision is Decision.REVIEW)
        skip_n = sum(1 for r in rows if r["verdict"].decision is Decision.SKIP)
        avg = sum(r["match"].score for r in rows) / total
        lines.append(
            f"{label:<22}{f'{passed}/{len(rows)}':>10}{apply_n:>8}{review_n:>8}{skip_n:>8}{avg:>9.1f}"
        )
    return "\n".join(lines)
