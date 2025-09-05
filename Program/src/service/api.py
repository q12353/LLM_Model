# -*- coding: utf-8 -*-
""" 
本模块提供一个基于 FastAPI 的推荐服务(API)。

包含两个主要接口：
- POST /recommend: 根据用户最近行为以及(可选的)显式偏好，生成策略，检索候选并进行策略重排，返回Top-K的item与中文解释。
- GET  /health: 用于健康检查，返回LLM加载状态、向量索引状态等信息。

主要依赖与语法说明：
- FastAPI: 使用 @app.post / @app.get 装饰器声明路由，函数签名中的参数类型由 Pydantic 模型提供数据校验与解析。
- Pydantic BaseModel: 定义请求与响应的数据结构，字段通过类型注解(typing)声明；可在字段后添加默认值与注释；
  例如: class RecommendRequest(BaseModel): user_id: str 表示 user_id 是必填字符串；top_k: int = 5 表示带默认值的整数。
- typing: List/Dict/Optional/Any 等类型用于静态类型标注，帮助IDE与读者理解数据结构，但不影响运行时行为。
- JSONResponse: 显式设置响应的 media_type 为 application/json; charset=utf-8，避免编码问题。
- 本文件中不改变任何业务逻辑，仅添加注释与文档字符串，确保可读性。
"""
import os
import re
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from fastapi.responses import JSONResponse

from src.policy.local_llm import LocalLLM
from src.rerank.strategy_rerank import StrategyReranker
from src.retrieval.vector_search import VectorSearchEngine

# 实例化 FastAPI 应用，title/version 仅作元信息展示，无业务影响
app = FastAPI(title="Local Recommender API", version="0.1.0")

# 模型路径（请将GGUF模型文件放在 程序/models 目录）
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "..", ".."))  # 指向 程序/
MODEL_DIR = os.path.join(PROJECT_ROOT, 'models')
DEFAULT_MODEL_PATH = os.path.join(MODEL_DIR, 'qwen2.5-3b-instruct-q4_k_m.gguf')

# 允许通过环境变量覆盖模型路径；os.getenv(key, default) 在环境未设置时返回默认值
MODEL_PATH = os.getenv("GGUF_MODEL_PATH", DEFAULT_MODEL_PATH)

# 初始化本地LLM 封装器；若模型不可用，llm.available 会为 False
llm = LocalLLM(model_path=MODEL_PATH)

# 初始化向量检索引擎与重排器
vector_engine = VectorSearchEngine()
try:
    # 尝试加载亚马逊商品数据
    import json
    amazon_data_path = os.path.join(PROJECT_ROOT, 'data', 'amazon_products.json')
    
    if os.path.exists(amazon_data_path):
        print(f"加载亚马逊商品数据: {amazon_data_path}")
        with open(amazon_data_path, 'r', encoding='utf-8') as f:
            amazon_products = json.load(f)
        
        # 转换为向量引擎需要的格式
        vector_items = []
        for product in amazon_products:
            vector_item = {
                "item_id": product['id'],
                "title": product['title'],
                "description": product['description'],
                "category": product['category'],
                "tags": product['tags']
            }
            vector_items.append(vector_item)
        
        vector_engine.add_items(vector_items)
        print(f"成功加载 {len(vector_items)} 个亚马逊商品到向量索引")
    else:
        print(f"警告：亚马逊商品数据文件不存在: {amazon_data_path}")
        print("请运行 data_integration.py 脚本来生成商品数据")
        _vector_init_error = "商品数据文件不存在，请先运行数据集成脚本"
except Exception as e:
    # 避免启动直接崩溃，检索模块失败时继续启动服务并在 /health 暴露错误
    print(f"加载商品数据失败: {e}")
    _vector_init_error = str(e)
else:
    _vector_init_error = None

# 策略重排器，内部根据策略对候选进行加权重排
reranker = StrategyReranker()


class Preferences(BaseModel):
    """显式用户偏好（可选）。
    - 使用 Pydantic BaseModel 定义字段与默认值，API 层会自动做数据校验与解析。
    - focus_categories/preferred_attributes/focus_keywords: 用 List[str] 表示字符串数组。
    - price_sensitivity: 限定为 'budget' | 'mid-range' | 'premium' 三档的字符串（此处用注释约定，未强制枚举）。
    - diversity_level: 推荐多样性偏好，'low' | 'medium' | 'high'。
    """
    focus_categories: List[str] = []
    preferred_attributes: List[str] = []
    price_sensitivity: str = "mid-range"  # budget | mid-range | premium
    diversity_level: str = "medium"        # low | medium | high
    focus_keywords: List[str] = []


class RecommendRequest(BaseModel):
    """/recommend 请求体。
    字段说明：
    - user_id: 用户唯一标识。
    - recent_item_ids: 最近交互的 item_id 列表，用于构造查询与意图。
    - top_k: 需要返回的结果数量，默认为 5。
    - preferences: 可选的显式偏好；若提供，将跳过LLM，直接按该偏好构造策略。
    """
    user_id: str
    recent_item_ids: List[str]
    top_k: int = 5
    preferences: Optional[Preferences] = None  # 用户可选的显式喜好


class RecommendResponse(BaseModel):
    """/recommend 响应体。
    - topk_items: Top-K 的 item_id 列表。
    - strategy_json: 生成或映射后的策略JSON（供前端/调试使用）。
    - explanation: 中文解释文本，概述过滤与重排理由。
    """
    topk_items: List[str]
    strategy_json: Dict[str, Any]
    explanation: str


def compute_user_state(user_id: str, recent_item_ids: List[str]) -> Dict[str, Any]:
    """根据用户最近行为构造一个轻量的用户状态。
    参数:
        user_id: 用户ID。
        recent_item_ids: 最近交互的项目ID列表。
    返回:
        字典，包含 user_id / recent_item_ids / intent_summary（用逗号拼接的摘要）。
    """
    # 简化：直接把最近交互的词当做意图摘要
    intent_summary = ", ".join(recent_item_ids)
    return {
        "user_id": user_id,
        "recent_item_ids": recent_item_ids,
        "intent_summary": intent_summary,
    }


# -------- 乱码自修复（UTF-8 被误按 Latin-1/CP1252 解码的兜底修复）--------
# 使用预编译的正则，加速匹配并减少重复编译开销
_MOJIBAKE_HINT = re.compile(r"[ÃÂåæçéèíóúñïðØøÅÄÖÜßœ]|\x1a")
_CJK_CHAR = re.compile(r"[\u4e00-\u9fff]")

def _try_fix_mojibake(s: str) -> str:
    """尝试修复常见的 UTF-8 -> Latin-1/CP1252 错误解码导致的乱码。
    实现原理：
    - 若字符串包含典型乱码提示字符，则尝试按 latin1 回编码，再以 utf-8 解码。
    - 仅当修复后出现 CJK 字符时，才采用修复结果，避免误判。
    """
    try:
        if not isinstance(s, str):
            return s
        # 含有典型乱码提示字符时，再尝试修复
        if not _MOJIBAKE_HINT.search(s):
            return s
        fixed = s.encode('latin1', errors='strict').decode('utf-8', errors='strict')
        # 仅在修复后出现 CJK 字符时才采用，避免误修
        if _CJK_CHAR.search(fixed):
            return fixed
        return s
    except Exception:
        # 任意异常直接返回原字符串，确保鲁棒性
        return s

def _fix_obj(o: Any):
    """递归地对 dict/list/str 结构做 _try_fix_mojibake 兜底。
    - dict: 对每个 value 递归处理。
    - list: 对每个元素递归处理。
    - str: 尝试修复。
    其他类型: 原样返回。
    """
    if isinstance(o, dict):
        return {k: _fix_obj(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_fix_obj(v) for v in o]
    if isinstance(o, str):
        return _try_fix_mojibake(o)
    return o
# ------------------------------------------------------------------------


def apply_hard_filter(candidates: List[Any], strategy: Dict[str, Any]) -> List[Any]:
    """基于策略JSON进行元数据硬过滤（类目/价格）。
    参数:
        candidates: 向量检索返回的候选对象列表（元素通常包含 item_id/score/metadata）。
        strategy: 策略JSON，读取 recommendation_strategy 中的 focus_categories 与 price_sensitivity。
    返回:
        通过过滤的候选列表；若全部被过滤，为避免空结果则回退到原 candidates。
    说明:
        - 将 price_sensitivity(字符串) 映射为价格区间 [min,max] 后进行范围判断。
        - 若 focus_categories 非空，则要求候选 metadata.category 必须在其中。
    """
    rec = (strategy or {}).get("recommendation_strategy", {})
    focus_categories = set((rec.get("focus_categories") or []))
    price_sens = (rec.get("price_sensitivity") or "mid-range").lower()

    # 将 price_sensitivity 映射为价格区间
    price_min, price_max = 0.0, 1e9
    if price_sens == "budget":
        price_min, price_max = 0, 100
    elif price_sens == "mid-range":
        price_min, price_max = 100, 500
    elif price_sens == "premium":
        price_min, price_max = 500, 1e9

    def ok(meta: Dict[str, Any]) -> bool:
        # 类目过滤（若给出）
        if focus_categories:
            cat = (meta or {}).get("category")
            if not cat or cat not in focus_categories:
                return False
        # 价格过滤（若商品含 price 字段）
        price = (meta or {}).get("price")
        if isinstance(price, (int, float)):
            if not (price_min <= float(price) <= price_max):
                return False
        return True

    out = []
    for c in candidates:
        meta = getattr(c, 'metadata', None) or {}
        if ok(meta):
            out.append(c)
    # 若全被过滤，回退到原候选，避免空结果
    return out if out else candidates


def generate_chinese_explanation(reranked: List[Any], strategy: Dict[str, Any]) -> str:
    """生成中文推荐解释。
    参数:
        reranked: 重排后的候选列表
        strategy: 策略JSON
    返回:
        简洁的中文解释文本
    """
    if not reranked:
        return "暂无推荐结果"
    
    # 获取策略信息
    rec_strategy = strategy.get("recommendation_strategy", {})
    approach = rec_strategy.get("approach", "category_focused")
    focus_categories = rec_strategy.get("focus_categories", [])
    price_sensitivity = rec_strategy.get("price_sensitivity", "mid-range")
    
    # 价格敏感度中文映射
    price_map = {
        "budget": "经济实惠",
        "mid-range": "中等价位",
        "premium": "高端品质"
    }
    price_desc = price_map.get(price_sensitivity, "中等价位")
    
    # 构建解释
    explanation_parts = []
    
    # 基础推荐策略说明
    if approach == "category_focused" and focus_categories:
        categories_str = "、".join(focus_categories[:2])  # 最多显示2个类别
        explanation_parts.append(f"基于{categories_str}类别")
    
    explanation_parts.append(f"为您推荐{price_desc}的商品")
    
    # 添加匹配理由统计
    total_reasons = 0
    category_matches = 0
    tag_matches = 0
    
    for candidate in reranked[:3]:  # 只统计前3个
        if hasattr(candidate, 'reasons') and candidate.reasons:
            total_reasons += len(candidate.reasons)
            for reason in candidate.reasons:
                if "类别匹配" in reason:
                    category_matches += 1
                elif "标签匹配" in reason:
                    tag_matches += 1
    
    if category_matches > 0:
        explanation_parts.append(f"其中{category_matches}个商品类别匹配")
    if tag_matches > 0:
        explanation_parts.append(f"{tag_matches}个商品标签匹配")
    
    return "，".join(explanation_parts) + "。"


@app.post("/recommend", response_model=RecommendResponse)
def recommend(req: RecommendRequest):
    """推荐主流程（FastAPI 路由处理函数）。
    处理步骤：
    1) 基于请求构造 user_state；
    2) 若提供 preferences，则直接用其构造策略(跳过LLM)；否则调用本地 LLM 生成结构化策略；
    3) 使用 recent_item_ids 构造简单查询做向量检索；
    4) 对检索结果做硬过滤（类目/价格）；
    5) 根据策略进行软偏好重排，得到 Top-K；
    6) 组合中文解释 explanation 并返回。
    注：@app.post 装饰器将该函数注册为 POST /recommend 路由，response_model 会驱动响应校验/序列化。
    """
    # 计算用户状态
    user_state = compute_user_state(req.user_id, req.recent_item_ids)

    # 若用户提供了偏好，则优先使用偏好构建策略，跳过LLM
    if req.preferences is not None:
        prefs = req.preferences
        strategy = {
            "user_intent_analysis": {
                "primary_intent": "基于用户提供的偏好进行推荐",
                "secondary_intent": "",
                "description": user_state.get("intent_summary", "")
            },
            "recommendation_strategy": {
                "approach": "category_focused",
                "focus_categories": prefs.focus_categories or [],
                "preferred_attributes": prefs.preferred_attributes or [],
                "price_sensitivity": (prefs.price_sensitivity or "mid-range"),
                "diversity_level": (prefs.diversity_level or "medium"),
                "focus_keywords": prefs.focus_keywords or [],
            },
            "personalization": {
                "user_profile": "manual",
                "confidence": 0.9,
            }
        }
    else:
        if not llm.available:
            # 抛出 HTTP 503 错误：FastAPI 将捕获并序列化为标准JSON错误响应
            raise HTTPException(
                status_code=503,
                detail=(
                    "本地LLM模型未就绪。请安装 llama-cpp-python 并将GGUF模型文件放置在 'Program/models' 目录下（如 qwen2.5-3b-instruct-q4_k_m.gguf），或设置 GGUF_MODEL_PATH 环境变量指向模型路径。"
                ),
            )
        # 生成结构化策略JSON
        strategy = llm.generate_strategy_json(user_state)

    # 候选检索：利用用户最近交互构造查询（简单拼接）
    query_text = " ".join(req.recent_item_ids) or user_state.get("intent_summary", "")
    # 若向量引擎未就绪(index为None)，返回空列表以避免异常
    vector_results = vector_engine.search(query=query_text, top_k=max(req.top_k * 3, 10)) if getattr(vector_engine, 'index', None) else []

    # 硬过滤（类目/价格）
    vector_results = apply_hard_filter(vector_results, strategy)

    # 策略驱动重排（软偏好）
    reranked = reranker.rerank(vector_results, strategy, top_k=req.top_k)
    topk_items = [c.item_id for c in reranked]

    # 生成中文解释
    explanation = generate_chinese_explanation(reranked, strategy)

    # 对可能的乱码进行兜底修复
    strategy_fixed = _fix_obj(strategy)
    explanation_fixed = _fix_obj(explanation)

    # 使用 Pydantic 模型进行响应序列化，确保字段类型正确
    resp_model = RecommendResponse(topk_items=topk_items, strategy_json=strategy_fixed, explanation=explanation_fixed)
    return JSONResponse(content=resp_model.model_dump(), media_type="application/json; charset=utf-8")


@app.get("/health")
def health():
    """健康检查端点，便于外部探活与排错。
    返回字段：
    - status: 固定为 ok 表示服务函数可执行；
    - llm_loaded: 本地LLM是否就绪；
    - llm_error: LLM加载失败时的错误信息（若有）；
    - model_path: LLM 模型路径；
    - vector_ready: 向量索引是否可用及包含条目；
    - vector_error: 向量模块初始化的异常（若有）。
    """
    payload = {
        "status": "ok",
        "llm_loaded": llm.available,
        "llm_error": getattr(llm, "_error", None),
        "model_path": MODEL_PATH,
        "vector_ready": getattr(vector_engine, "index", None) is not None and getattr(vector_engine.index, "ntotal", 0) > 0,
        "vector_error": _vector_init_error,
    }
    return JSONResponse(content=payload, media_type="application/json; charset=utf-8")