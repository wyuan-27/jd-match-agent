# -*- coding: utf-8 -*-
"""用 LangGraph 组装的 Agent 状态机。

图结构：
    parse ─▶ validate ─┬─▶ resume ─▶ score ─▶ decide ─▶ generate ─┬─▶ [save] ─▶ END
                       └─▶ clarify ─▶ END                        └─▶ END（放弃）

- 条件边：抽取信息不全时走 clarify，而不是硬猜；放弃的岗位只出结论不入库。
- 中断点：--review 模式下在 save 前中断，等人工确认后才落库（Human-in-the-loop）。
- 检查点：MemorySaver 让中断后可以恢复，也顺带做了同会话的多轮记忆。
"""
from __future__ import annotations

from functools import partial

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, StateGraph

from config import Settings
from llm import LLMClient
from nodes import (
    Ctx,
    State,
    clarify_node,
    decide_node,
    generate_node,
    parse_node,
    resume_node,
    route_after_generate,
    route_after_validate,
    save_node,
    score_node,
    validate_node,
)

# 检查点里存的是 schema.py 的 pydantic 对象，显式声明允许，避免反序列化告警
_ALLOWED = [
    ("schema", name)
    for name in (
        "JD",
        "Resume",
        "Availability",
        "Project",
        "MatchResult",
        "GapItem",
        "GapStatus",
        "Verdict",
        "Decision",
        "Application",
    )
]


def build_graph(settings: Settings, llm: LLMClient | None = None, require_approval: bool = False):
    ctx = Ctx(settings=settings, llm=llm or LLMClient(settings))

    g = StateGraph(State)
    g.add_node("parse", partial(parse_node, ctx=ctx))
    g.add_node("validate", partial(validate_node, ctx=ctx))
    g.add_node("clarify", partial(clarify_node, ctx=ctx))
    g.add_node("resume", partial(resume_node, ctx=ctx))
    g.add_node("score", partial(score_node, ctx=ctx))
    g.add_node("decide", partial(decide_node, ctx=ctx))
    g.add_node("generate", partial(generate_node, ctx=ctx))
    g.add_node("save", partial(save_node, ctx=ctx))

    g.set_entry_point("parse")
    g.add_edge("parse", "validate")
    g.add_conditional_edges(
        "validate", route_after_validate, {"resume": "resume", "clarify": "clarify"}
    )
    g.add_edge("resume", "score")
    g.add_edge("score", "decide")
    g.add_edge("decide", "generate")
    g.add_conditional_edges(
        "generate", route_after_generate, {"save": "save", "end": END}
    )
    g.add_edge("save", END)
    g.add_edge("clarify", END)

    if require_approval:
        return g.compile(
            checkpointer=MemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=_ALLOWED)),
            interrupt_before=["save"],
        )
    return g.compile()
