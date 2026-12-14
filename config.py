# -*- coding: utf-8 -*-
"""运行配置：路径、阈值、场景开关。

场景（scenario）是这个项目最有意思的一个旋钮：
同一个简历、同一批 JD，只要把"可连续实习月数"从 2 改成 6，匹配分和决策会整体变化。
面试时这就是一个现成的 what-if 对照实验。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
JD_DIR = DATA_DIR / "jds"
OUTPUT_DIR = ROOT / "output"
DB_PATH = ROOT / "applications.db"
RESUME_PATH = DATA_DIR / "resume.json"


def _load_dotenv(path: Path = ROOT / ".env") -> None:
    """极简 .env 加载，避免为了一行配置引入 python-dotenv。

    已存在的环境变量优先，不被 .env 覆盖。
    """
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv()

# 决策阈值
APPLY_THRESHOLD = 70
REVIEW_THRESHOLD = 50

# 投递去重窗口（天）
DEDUP_WINDOW_DAYS = 30

SCENARIOS: dict[str, dict] = {
    # 现实场景：只能寒暑假集中实习，最长连续 2 个月
    "winter_summer": {"label": "寒暑假集中（≤2 个月）", "months": 2},
    # 假设场景：如果愿意并且能做到连续 6 个月
    "longterm": {"label": "可连续 6 个月", "months": 6},
    # 中间场景
    "three_months": {"label": "可连续 3 个月", "months": 3},
}


@dataclass
class Settings:
    scenario: str = "winter_summer"
    use_llm: bool = True
    require_approval: bool = False
    model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "qwen-plus"))
    api_key: str | None = field(
        default_factory=lambda: os.getenv("DASHSCOPE_API_KEY") or os.getenv("OPENAI_API_KEY")
    )
    base_url: str | None = field(
        default_factory=lambda: os.getenv(
            "LLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
        )
    )

    @property
    def months_override(self) -> int:
        return SCENARIOS.get(self.scenario, {}).get("months", 2)

    @property
    def scenario_label(self) -> str:
        return SCENARIOS.get(self.scenario, {}).get("label", self.scenario)


def ensure_dirs() -> None:
    for d in (DATA_DIR, JD_DIR, OUTPUT_DIR):
        d.mkdir(parents=True, exist_ok=True)
