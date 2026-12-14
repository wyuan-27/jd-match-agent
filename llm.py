# -*- coding: utf-8 -*-
"""LLM 客户端封装。

两条硬性要求：
1. 没有配置 Key 时必须能跑 —— 全部降级到规则路径，而不是抛异常。
2. 返回值必须是"可解析的 JSON"，解析失败要能重试，再失败就降级。

这就是简历里那句「抽取失败自动降级规则匹配重试」的实现。
"""
from __future__ import annotations

import json
import re
from typing import Any

from config import Settings


class LLMClient:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._client = None
        self._disabled_reason: str | None = None
        if not settings.use_llm:
            self._disabled_reason = "已通过 --no-llm 禁用"
        elif not settings.api_key:
            self._disabled_reason = "未配置 DASHSCOPE_API_KEY / OPENAI_API_KEY"
        else:
            try:
                from openai import OpenAI

                self._client = OpenAI(
                    api_key=settings.api_key,
                    base_url=settings.base_url,
                    timeout=60,
                )
            except Exception as exc:  # pragma: no cover - 依赖缺失时降级
                self._disabled_reason = f"客户端初始化失败: {exc}"

    @property
    def available(self) -> bool:
        return self._client is not None

    @property
    def disabled_reason(self) -> str | None:
        return self._disabled_reason

    # ------------------------------------------------------------ 基础调用

    def _chat(self, system: str, user: str, json_mode: bool = False) -> str:
        if not self.available:
            raise RuntimeError("LLM 不可用")
        kwargs: dict[str, Any] = {
            "model": self.settings.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.1,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        resp = self._client.chat.completions.create(**kwargs)
        return resp.choices[0].message.content or ""

    @staticmethod
    def _loads(text: str) -> dict:
        """宽容解析：去掉 ```json 围栏、截取第一个完整对象。"""
        text = (text or "").strip()
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S).strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            start, end = text.find("{"), text.rfind("}")
            if start != -1 and end > start:
                return json.loads(text[start : end + 1])
            raise

    def chat_json(self, system: str, user: str, retries: int = 1) -> dict:
        """调用并返回 dict；失败重试一次，仍失败抛异常由上层降级。"""
        last_exc: Exception | None = None
        for _ in range(retries + 1):
            try:
                return self._loads(self._chat(system, user, json_mode=True))
            except Exception as exc:
                last_exc = exc
        raise RuntimeError(f"LLM JSON 解析失败: {last_exc}")

    def chat_text(self, system: str, user: str) -> str:
        return self._chat(system, user, json_mode=False).strip()
