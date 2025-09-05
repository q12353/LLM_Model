# -*- coding: utf-8 -*-
# 本地离线LLM封装：llama-cpp-python + GGUF 模型
# 默认使用Qwen2.5-3B-Instruct量化模型（需手动下载至 程序/models/）

import os
import json
from typing import Dict, Any

class LocalLLM:
    """本地LLM适配器：包装 llama-cpp-python 的最小调用。
    
    关键点：
    - 延迟导入 llama_cpp，避免未安装时模块导入阶段直接失败；
    - 通过 available 标记暴露是否可用；
    - 将模型输出(可能有偏差)规整为下游 StrategyReranker 所需 schema；
    - 所有对外文本统一要求中文，便于用户理解。
    """
    def __init__(self, model_path: str, n_ctx: int = 4096, n_threads: int = None, n_gpu_layers: int = 0):
        # 构造参数说明：
        # - model_path: GGUF 模型路径
        # - n_ctx: 上下文窗口大小
        # - n_threads: 线程数，默认使用 CPU 核心数
        # - n_gpu_layers: GPU 加速层数（0 表示仅CPU）
        self.model_path = model_path
        self.n_ctx = n_ctx
        # 为避免底层库对 None 类型不兼容，默认使用 CPU 核心数
        self.n_threads = os.cpu_count() if n_threads is None else n_threads
        self.n_gpu_layers = n_gpu_layers
        self.available = False
        self._llm = None
        self._error = None
        try:
            from llama_cpp import Llama  # type: ignore
            if not os.path.exists(model_path):
                # 模型文件不存在，延迟加载失败
                self._error = f"模型文件不存在: {model_path}"
                return
            # 初始化底层 Llama 实例
            self._llm = Llama(model_path=model_path, n_ctx=n_ctx, n_threads=self.n_threads, n_gpu_layers=n_gpu_layers)
            self.available = True
        except Exception as e:  # ImportError 或加载异常
            # 将异常消息保存，供 /health 或上层错误提示使用
            self._error = str(e)
            self.available = False

    def _build_prompt(self, user_state: Dict[str, Any]) -> str:
        """构造用于生成结构化策略的提示词（prompt）。
        
        设计要点：
        - 明确要求严格的 JSON 输出（中文），减少解析失败；
        - 给出目标 schema 的字段结构，约束模型输出范围；
        - 将 user_state 以 JSON 形式提供，便于模型抽取关键信息。
        """
        # 目标 schema（仅作为提示，不参与解析）
        schema = {
            "user_intent_analysis": {
                "primary_intent": "字符串",
                "secondary_intent": "字符串",
                "description": "字符串"
            },
            "recommendation_strategy": {
                "approach": "枚举('category_focused','attribute_focused','hybrid')",
                "focus_categories": ["字符串数组"],
                "preferred_attributes": ["字符串数组"],
                "price_sensitivity": "枚举('budget','mid-range','premium')",
                "diversity_level": "枚举('low','medium','high')",
                "focus_keywords": ["字符串数组"]
            },
            "personalization": {
                "user_profile": "字符串",
                "confidence": "数字(0~1)"
            }
        }
        instruction = (
            "你是一个推荐策略专家。基于给定的用户状态，输出严格的JSON格式，使用中文描述。"
            "不要在JSON之外包含任何额外文本。字段值必须简洁且使用中文。"
        )
        return (
            f"指令:\n{instruction}\n\n"
            f"用户状态 (JSON):\n{json.dumps(user_state, ensure_ascii=False)}\n\n"
            f"只输出JSON (严格遵循schema {schema})。"
        )

    def generate_strategy_json(self, user_state: Dict[str, Any]) -> Dict[str, Any]:
        """调用本地模型生成策略，并将其规整为统一schema。
        
        步骤：
        1) 构造 prompt；
        2) 调用 create_completion 接口获取原始文本输出；
        3) 提取 JSON 片段并解析；
        4) 将旧/异常结构映射到统一 schema。
        """
        if not self.available or self._llm is None:
            raise RuntimeError(self._error or "LLM未就绪")

        prompt = self._build_prompt(user_state)
        # 为了兼容性，使用 completion 接口，并要求只输出 JSON
        out = self._llm.create_completion(
            prompt=prompt,
            max_tokens=256,
            temperature=0.2,
            top_p=0.9,
            # 不设置 stop，避免截断JSON
        )
        text = out["choices"][0]["text"].strip()

        # 解析JSON（容错）
        json_text = self._extract_json(text)
        try:
            data = json.loads(json_text)
        except Exception:
            # 兜底：给出保守旧schema策略，保证后续流程不中断
            data = {
                "category": "默认",
                "key_features": ["轻便"],
                "price_range": [0, 9999],
                "exclude_tags": [],
            }
        # 将可能的旧schema或不完整结果，统一转换为重排器所需schema
        return self._to_reranker_schema(data, user_state)

    @staticmethod
    def _extract_json(text: str) -> str:
        """从原始文本中提取第一个完整的花括号 JSON 片段。
        - 若找不到，则原样返回文本，由上层做解析兜底。
        """
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return text[start:end+1]
        return text

    @staticmethod
    def _infer_price_sensitivity(price_min: float, price_max: float) -> str:
        """根据价格区间推断 price_sensitivity 字段（简单规则）。"""
        try:
            if price_max <= 100:
                return "budget"
            if price_min >= 200:
                return "premium"
        except Exception:
            pass
        return "mid-range"

    def _to_reranker_schema(self, data: Dict[str, Any], user_state: Dict[str, Any]) -> Dict[str, Any]:
        """
        将模型输出（可能为新/旧schema）统一转换为 StrategyReranker 期望的结构。
        旧schema: {category, key_features, price_range[min,max], exclude_tags}
        新schema: {user_intent_analysis, recommendation_strategy{...}, personalization}
        
        处理策略：
        - 若已是新schema：做字段补全(setdefault)后直接返回；
        - 若为旧schema：按字段映射到新schema，并推断 price_sensitivity。
        """
        # 若已是新schema，做基本补全后直接返回
        if isinstance(data, dict) and "recommendation_strategy" in data:
            strategy = data.get("recommendation_strategy", {})
            strategy.setdefault("approach", "category_focused")
            strategy.setdefault("focus_categories", [])
            strategy.setdefault("preferred_attributes", [])
            strategy.setdefault("price_sensitivity", "mid-range")
            strategy.setdefault("diversity_level", "medium")
            strategy.setdefault("focus_keywords", [])
            data["recommendation_strategy"] = strategy

            uia = data.get("user_intent_analysis", {})
            if not isinstance(uia, dict):
                uia = {}
            uia.setdefault("primary_intent", "基于最近行为的推荐")
            uia.setdefault("secondary_intent", "")
            uia.setdefault("description", user_state.get("intent_summary", "根据最近交互生成策略"))
            data["user_intent_analysis"] = uia

            pers = data.get("personalization", {})
            if not isinstance(pers, dict):
                pers = {}
            pers.setdefault("user_profile", "默认")
            pers.setdefault("confidence", 0.6)
            data["personalization"] = pers
            return data

        # 否则，按旧schema字段进行映射
        category = (data or {}).get("category", "默认")
        key_features = (data or {}).get("key_features", []) or []
        price_range = (data or {}).get("price_range", [0, 9999])
        try:
            pmin = float(price_range[0]) if isinstance(price_range, (list, tuple)) and len(price_range) > 0 else 0.0
            pmax = float(price_range[1]) if isinstance(price_range, (list, tuple)) and len(price_range) > 1 else 9999.0
        except Exception:
            pmin, pmax = 0.0, 9999.0
        price_sense = self._infer_price_sensitivity(pmin, pmax)

        structured = {
            "user_intent_analysis": {
                "primary_intent": "基于最近行为的推荐",
                "secondary_intent": "",
                "description": user_state.get("intent_summary", "根据最近交互生成策略")
            },
            "recommendation_strategy": {
                "approach": "category_focused",
                "focus_categories": [category] if category else [],
                "preferred_attributes": key_features,
                "price_sensitivity": price_sense,
                "diversity_level": "medium",
                "focus_keywords": key_features,
            },
            "personalization": {
                "user_profile": "默认",
                "confidence": 0.6
            }
        }
        return structured