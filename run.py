# -*- coding: utf-8 -*-
"""命令行入口。

常用：
    python run.py                       # 批量跑 data/jds 下所有 JD，生成报告
    python run.py --jd data/jds/x.txt    # 只跑一条
    python run.py --review               # 在落库前人工确认（Human-in-the-loop）
    python run.py --compare              # 三个实习时长场景对照
    python run.py --list                 # 查看已记录的投递建议
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import config
import report
import store
from config import Settings
from graph import build_graph
from llm import LLMClient
from schema import Decision
from tools import load_resume

_CN = {Decision.APPLY: "建议投递", Decision.REVIEW: "可投但需补", Decision.SKIP: "建议放弃"}


def _collect_jds(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(p for p in path.glob("*.txt"))


def _run_one(app, jd_path: Path, review: bool = False) -> dict:
    raw = jd_path.read_text(encoding="utf-8")
    payload = {"raw_jd": raw, "source_hint": jd_path.name}
    cfg = {"configurable": {"thread_id": jd_path.stem}}
    state = app.invoke(payload, cfg) if review else app.invoke(payload)

    if review:
        jd, match, verdict = state.get("jd"), state.get("match"), state.get("verdict")
        if jd is not None and verdict is not None and verdict.decision is not Decision.SKIP:
            print("\n" + "=" * 66)
            print(f"{jd.company} · {jd.title}")
            print(f"分数 {match.score}｜{_CN[verdict.decision]}｜{verdict.reason}")
            print("-" * 66)
            print(state.get("draft", ""))
            print("-" * 66)
            ans = ""
            try:
                ans = input("确认写入投递记录？[y/N] ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                ans = "n"
            if ans != "y":
                print("已放弃，不写入记录。")
                return {**state, "app": None}
            try:
                state = app.invoke(None, cfg)
            except Exception:
                pass
    return state


def _rows(states: list[dict]) -> list[dict]:
    return [s for s in states if s.get("jd") and s.get("match") and s.get("verdict")]


def cmd_batch(args, settings: Settings) -> None:
    files = _collect_jds(Path(args.batch))
    if not files:
        print(f"没有找到 JD 文件：{args.batch}")
        return

    app = build_graph(settings, require_approval=False)
    states = []
    for f in files:
        state = _run_one(app, f)
        states.append(state)
        jd = state.get("jd")
        match = state.get("match")
        verdict = state.get("verdict")
        if jd is None or match is None:
            print(f"[  -] 信息不足，已走澄清分支：{state.get('question', '')}")
            continue
        print(f"[{match.score:>3}] {_CN[verdict.decision]:<10} {jd.company} · {jd.title[:20]}  {verdict.reason[:28]}")

    rows = _rows(states)
    text = report.build_report(rows, settings.scenario_label, title="个人简历缺口报告")
    path = report.save_report(text, name=f"report_{settings.scenario}.md")
    print()
    print(text)
    print(f"\n报告已写入：{path}")
    if args.open:
        _open(path)


def cmd_compare(settings: Settings) -> None:
    results: dict[str, list[dict]] = {}
    files = _collect_jds(Path(config.JD_DIR))
    for name, meta in config.SCENARIOS.items():
        s = Settings(scenario=name, use_llm=settings.use_llm, api_key=settings.api_key, base_url=settings.base_url)
        app = build_graph(s, require_approval=False)
        results[meta["label"]] = _rows([_run_one(app, f) for f in files])
    print(report.compare_table(results))


def cmd_list() -> None:
    rows = store.list_applications()
    if not rows:
        print("还没有记录。先跑一次 python run.py")
        return
    print(f"{'公司':<18}{'岗位':<26}{'分数':>5}  {'状态':<10}时间")
    print("-" * 78)
    for r in rows:
        print(f"{r.company:<18}{r.title[:24]:<26}{r.score:>5}  {r.status:<10}{r.created_at[:19]}")


def _open(path: Path) -> None:
    try:
        import subprocess

        if sys.platform == "win32":
            subprocess.run(["cmd", "/c", "start", "", str(path)], check=False)
        elif sys.platform == "darwin":
            subprocess.run(["open", str(path)], check=False)
        else:
            subprocess.run(["xdg-open", str(path)], check=False)
    except Exception:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="求职匹配 Agent：JD 结构化 + 简历缺口分析")
    parser.add_argument("--jd", help="单条 JD 文件路径（.txt）")
    parser.add_argument("--batch", default=str(config.JD_DIR), help="批量目录，默认 data/jds")
    parser.add_argument("--scenario", default="winter_summer", choices=list(config.SCENARIOS))
    parser.add_argument("--no-llm", action="store_true", help="强制走规则路径，不需要 API Key")
    parser.add_argument("--review", action="store_true", help="落库前人工确认")
    parser.add_argument("--compare", action="store_true", help="多场景对照")
    parser.add_argument("--list", action="store_true", help="查看投递记录")
    parser.add_argument("--open", action="store_true", help="生成报告后自动打开")
    args = parser.parse_args()

    config.ensure_dirs()
    store.init_db()

    settings = Settings(scenario=args.scenario, use_llm=not args.no_llm)
    llm = LLMClient(settings)
    if llm.available:
        print(f"LLM：{settings.model} 已启用")
    else:
        print(f"LLM：未启用（{llm.disabled_reason}），走规则路径，结果依然完整")

    resume = load_resume()
    print(
        f"候选人：{resume.name} ｜ {resume.school} ｜ {resume.grad_year} 届 ｜ "
        f"场景：{settings.scenario_label}\n"
    )

    if args.list:
        cmd_list()
        return
    if args.compare:
        cmd_compare(settings)
        return
    if args.jd:
        app = build_graph(settings, require_approval=args.review)
        state = _run_one(app, Path(args.jd), review=args.review)
        jd = state.get("jd")
        if jd is None:
            print("解析失败。")
            return
        if not args.review:
            print("\n" + state.get("draft", ""))
        print("\n缺口：")
        for g in state["match"].gaps:
            if g.status.value == "miss":
                print(f"  - {g.dimension}: {g.suggestion}")
        print("\n执行日志：")
        for line in state.get("log", []):
            print(f"  · {line}")
        return

    cmd_batch(args, settings)


if __name__ == "__main__":
    main()
