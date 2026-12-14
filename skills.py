# -*- coding: utf-8 -*-
"""技能词表与归一化。

设计要点：JD 里同一个能力有十几种写法（"函数调用"/"Function Calling"/"工具调用"），
简历侧也一样。如果不做归一化，覆盖率算出来就是噪声。
所以这里维护一张 canonical 词表，两侧都先映射到 key，再比对。
"""
from __future__ import annotations

import re

# key -> (中文名, 同义词/写法, 权重)
# 权重：3 = JD 里的核心硬技能，2 = 常见要求，1 = 加分项
CANON: dict[str, tuple[str, list[str], int]] = {
    "python": ("Python", ["python"], 3),
    "java": ("Java", ["java"], 2),
    "sql": ("SQL", ["sql"], 2),
    "frontend": ("前端", ["vue", "react.js", "html", "css", "前端"], 1),
    "golang": ("Go", ["golang", "go 语言", "go语言"], 1),
    "cpp": ("C++", ["c++", "cpp"], 1),
    "rag": ("RAG", ["rag", "检索增强", "retrieval augmented"], 3),
    "langchain": ("LangChain", ["langchain"], 2),
    "langgraph": ("LangGraph", ["langgraph"], 3),
    "agent": ("Agent", ["agent", "智能体"], 3),
    "function_calling": ("Function Calling", ["function calling", "函数调用", "工具调用", "tool use", "tool calling"], 3),
    "mcp": ("MCP", ["mcp", "model context protocol"], 2),
    "react_loop": ("ReAct", ["react 框架", "react模式", "react 模式", "reactagent", "reasoning and acting"], 2),
    "multi_agent": ("多 Agent", ["multi-agent", "multi agent", "多智能体", "多 agent"], 2),
    "memory": ("记忆机制", ["memory", "记忆机制", "长短期记忆", "上下文记忆"], 2),
    "planning": ("任务规划", ["plan-and-execute", "任务规划", "任务分解", "planning"], 2),
    "prompt": ("Prompt 工程", ["prompt 工程", "prompt工程", "提示词", "prompt engineering"], 2),
    "sft": ("SFT", ["sft", "指令微调", "监督微调"], 2),
    "lora": ("LoRA", ["lora", "qlora", "peft"], 3),
    "dpo": ("DPO/RLHF", ["dpo", "rlhf", "偏好对齐"], 1),
    "pytorch": ("PyTorch", ["pytorch", "torch"], 3),
    "transformers": ("Transformers", ["transformers", "huggingface"], 2),
    "llama_factory": ("LLaMA-Factory", ["llama-factory", "llama factory"], 1),
    "vllm": ("推理加速", ["vllm", "sglang", "tensorrt", "推理加速"], 2),
    "vector_db": ("向量库", ["向量数据库", "向量库", "向量检索", "faiss", "qdrant", "chroma", "milvus"], 2),
    "milvus": ("Milvus", ["milvus"], 2),
    "embedding": ("Embedding", ["embedding", "向量化", "bge"], 2),
    "rerank": ("Rerank", ["rerank", "重排", "精排"], 2),
    "hybrid_search": ("混合检索", ["混合检索", "hybrid search", "多路召回"], 2),
    "bm25": ("BM25", ["bm25"], 2),
    "evaluation": ("评测体系", ["评测", "benchmark", "badcase", "离线评测", "eval"], 3),
    "ragas": ("RAGAS", ["ragas"], 1),
    "fastapi": ("FastAPI", ["fastapi", "flask", "django"], 2),
    "backend": ("后端开发", ["后端", "服务端", "spring boot", "springboot"], 2),
    "docker": ("Docker", ["docker", "容器化"], 3),
    "k8s": ("K8s", ["kubernetes", "k8s"], 2),
    "redis": ("Redis", ["redis"], 1),
    "mysql": ("MySQL", ["mysql"], 1),
    "postgres": ("PostgreSQL", ["postgres", "pg数据库"], 1),
    "linux": ("Linux", ["linux"], 1),
    "git": ("Git", ["git"], 1),
    "streaming": ("流式输出", ["流式", "sse", "streaming"], 1),
    "observability": ("可观测性", ["可观测", "日志监控", "链路追踪", "监控告警"], 1),
    "ocr": ("文档解析", ["ocr", "rapidocr", "文档解析", "pdf 解析", "pdf/word", "document parsing"], 1),
    "cuda": ("CUDA", ["cuda"], 1),
    "claude_code": ("AI 编程工具", ["claude code", "cursor", "copilot", "vibe coding"], 1),
}

CORE_KEYS = {k for k, (_, _, w) in CANON.items() if w >= 3}

_ASCII_PATTERNS: dict[str, list[re.Pattern]] = {}
_CJK_ALIASES: dict[str, list[str]] = {}
_LABEL = {k: v[0] for k, v in CANON.items()}
_WEIGHT = {k: v[2] for k, v in CANON.items()}


def _build_index() -> None:
    for key, (_, aliases, _) in CANON.items():
        ascii_pats, cjk = [], []
        for alias in aliases:
            if re.fullmatch(r"[a-z0-9 .+\-_/]+", alias):
                body = re.escape(alias)
                ascii_pats.append(re.compile(rf"(?<![a-z0-9]){body}(?![a-z0-9])"))
            else:
                cjk.append(alias)
        _ASCII_PATTERNS[key] = ascii_pats
        _CJK_ALIASES[key] = cjk


_build_index()


def extract_skills(text: str) -> list[str]:
    """从任意文本中抽取 canoncial 技能 key（去重、保持权重降序）。"""
    low = (text or "").lower().replace("‐", "-")
    hits: set[str] = set()
    for key, pats in _ASCII_PATTERNS.items():
        if any(p.search(low) for p in pats):
            hits.add(key)
    for key, cjk in _CJK_ALIASES.items():
        if any(alias in low for alias in cjk):
            hits.add(key)
    # RAGAS / LangChain 这类包含关系：canonical 命中"更长"的那个时，去掉被它覆盖的短 key
    if "ragas" in hits and "rag" in hits:
        # "RAGAS" 被当作 RAG 命中时属于误判，只有在文本里另有独立 RAG 词才保留
        if not re.search(r"(?<![a-z0-9])rag(?![a-z0-9])", low):
            hits.discard("rag")
    return sorted(hits, key=lambda k: (-_WEIGHT[k], k))


def label_of(key: str) -> str:
    return _LABEL.get(key, key)


def weight_of(key: str) -> int:
    return _WEIGHT.get(key, 1)


def labels(keys: list[str]) -> list[str]:
    return [label_of(k) for k in keys]


def is_core(key: str) -> bool:
    return key in CORE_KEYS
