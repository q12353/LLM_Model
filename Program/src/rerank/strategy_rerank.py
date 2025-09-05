"""
策略驱动的重排序模块：整合语义检索与 LLM 策略

用到的关键语法与概念：
- dataclasses.dataclass：简化数据类定义，自动生成 __init__/__repr__ 等方法，适合承载候选项等结构化数据。
- typing：使用 List/Dict/Any/Optional 等类型注解，帮助阅读与IDE提示；类型注解仅用于静态检查，不影响运行时行为。
- 封装与职责分离：StrategyReranker 负责读取策略(JSON)并将其转为可计算的偏好，再与向量分数融合得到最终分数。
- 线性加权融合：final_score = vector_weight * vector_score + strategy_weight * strategy_score。
- 私有方法约定：以下划线开头的方法(_compute_* / _match_*)表示内部实现细节，不建议在类外部直接调用。
"""
# 原有说明：策略驱动的重排序模块：整合语义检索与LLM策略
import json
import re
from typing import List, Dict, Any, Optional
from dataclasses import dataclass


@dataclass
class RerankCandidate:
    """重排序候选项数据结构。
    字段说明：
    - item_id: 物品唯一标识符。
    - vector_score: 来自向量检索的相似度分数（一般为内积或余弦相似度）。
    - metadata: 物品元数据（如标题、类目、标签、全文文本、价格等）。
    - strategy_score: 策略匹配得分（0~1，越大越符合策略偏好）。
    - final_score: 最终融合分数 = vector_weight * vector_score + strategy_weight * strategy_score。
    - reasons: 与策略匹配的理由列表，便于可解释性展示。

    语法提示：使用dataclass可以省去手写__init__，字段可给出默认值；可变默认值如list需要在__post_init__中处理。
    """
    item_id: str
    vector_score: float  # 向量检索相似度分数
    metadata: Dict[str, Any]  # 项目元数据
    strategy_score: float = 0.0  # 策略匹配分数
    final_score: float = 0.0  # 最终综合分数
    reasons: List[str] = None  # 重排序理由
    
    def __post_init__(self):
        # 避免可变默认参数陷阱：默认使用 None，在这里创建独立的列表实例
        if self.reasons is None:
            self.reasons = []


class StrategyReranker:
    """基于LLM策略的候选集重排序器。
    
    参数:
        vector_weight: 向量相似度权重(0~1)。
        strategy_weight: 策略匹配权重(0~1)。
    
    注意：通常 vector_weight + strategy_weight 不强制等于1，但建议总和接近1便于理解；
    本实现中直接按给定权重线性组合，未做归一化。
    """
    
    def __init__(self, vector_weight: float = 0.4, strategy_weight: float = 0.6):
        """
        初始化重排序器。
        
        Args:
            vector_weight: 向量相似度权重
            strategy_weight: 策略匹配权重
        """
        self.vector_weight = vector_weight
        self.strategy_weight = strategy_weight

    def rerank(self, 
               vector_results: List[Dict], 
               strategy_json: Dict[str, Any], 
               top_k: int = 10) -> List[RerankCandidate]:
        """
        基于策略JSON重排序向量检索结果。
        
        流程：
        1) 将原始向量检索结果转为 RerankCandidate 对象；
        2) 调用 _compute_strategy_scores 计算每个候选的策略匹配分数；
        3) 计算最终分数(final_score)并按降序排序；
        4) 返回 Top-K 结果。
        
        Args:
            vector_results: 向量检索结果 [{item_id, score, metadata}, ...]
            strategy_json: LLM生成或手工构造的策略JSON
            top_k: 返回Top-K个候选
        
        Returns:
            List[RerankCandidate]: 重排序后的候选列表
        """
        if not vector_results:
            return []
        
        candidates = []
        
        # 转换为候选对象（结构化承载，便于后续打分与解释）
        for result in vector_results:
            candidate = RerankCandidate(
                item_id=result["item_id"],
                vector_score=result["score"],
                metadata=result["metadata"]
            )
            candidates.append(candidate)
        
        # 计算策略匹配分数
        self._compute_strategy_scores(candidates, strategy_json)
        
        # 计算最终综合分数
        self._compute_final_scores(candidates)
        
        # 排序并返回Top-K
        candidates.sort(key=lambda x: x.final_score, reverse=True)
        return candidates[:top_k]

    def _compute_strategy_scores(self, candidates: List[RerankCandidate], strategy_json: Dict[str, Any]):
        """计算策略匹配分数。
        
        说明：
        - 从 strategy_json 中提炼偏好(分类/标签/价格/关键词)，映射为可计算的偏好结构。
        - 对每个候选计算对应子分数，并以内部权重(0.3/0.2/0.2/0.3)线性组合为 strategy_score；
        - 将匹配到的维度以自然语言片段记录到 reasons 中，便于前端展示解释。
        """
        # 提取策略偏好
        preferences = self._extract_preferences(strategy_json)
        
        for candidate in candidates:
            score = 0.0
            reasons = []
            
            # 分类偏好匹配
            if preferences.get("preferred_categories"):
                category_score = self._match_categories(
                    candidate.metadata.get("category", ""), 
                    preferences["preferred_categories"]
                )
                score += category_score * 0.3
                if category_score > 0:
                    reasons.append(f"类别匹配({category_score:.2f})")
            
            # 标签偏好匹配
            if preferences.get("preferred_tags"):
                tag_score = self._match_tags(
                    candidate.metadata.get("tags", []), 
                    preferences["preferred_tags"]
                )
                score += tag_score * 0.2
                if tag_score > 0:
                    reasons.append(f"标签匹配({tag_score:.2f})")
            
            # 价格范围匹配（如果有价格信息）
            if preferences.get("price_range") and "price" in candidate.metadata:
                price_score = self._match_price_range(
                    candidate.metadata["price"], 
                    preferences["price_range"]
                )
                score += price_score * 0.2
                if price_score > 0:
                    reasons.append(f"价格匹配({price_score:.2f})")
            
            # 关键词偏好匹配
            if preferences.get("keywords"):
                keyword_score = self._match_keywords(
                    candidate.metadata.get("full_text", ""), 
                    preferences["keywords"]
                )
                score += keyword_score * 0.3
                if keyword_score > 0:
                    reasons.append(f"关键词匹配({keyword_score:.2f})")
            
            # 归一化到[0,1]的上限，避免权重叠加超过1
            candidate.strategy_score = min(score, 1.0)
            candidate.reasons = reasons

    def _compute_final_scores(self, candidates: List[RerankCandidate]):
        """计算最终综合分数。
        
        融合公式：final = vector_weight * vector_score + strategy_weight * strategy_score。
        注意：本函数不对分布做额外归一化，需确保上游分数范围合理。
        """
        for candidate in candidates:
            candidate.final_score = (
                self.vector_weight * candidate.vector_score + 
                self.strategy_weight * candidate.strategy_score
            )

    def _extract_preferences(self, strategy_json: Dict[str, Any]) -> Dict[str, Any]:
        """从策略JSON提取偏好信息，输出标准化偏好结构。
        
        返回结构示例：
        {
            "preferred_categories": [...],
            "preferred_tags": [...],
            "price_range": {"min": 50, "max": 200},
            "keywords": ["phone", "USB-C", ...]
        }
        
        逻辑说明：
        - focus_categories / preferred_attributes / price_sensitivity / focus_keywords 来自 recommendation_strategy。
        - 关键词还会从 user_intent_analysis.description 中用正则粗略抽取（中文/字母数字，长度>=2）。
        """
        preferences = {}
        
        # 提取推荐策略
        strategy = strategy_json.get("recommendation_strategy", {})
        
        # 分类偏好
        if "focus_categories" in strategy:
            preferences["preferred_categories"] = strategy["focus_categories"]
        
        # 标签偏好
        if "preferred_attributes" in strategy:
            preferences["preferred_tags"] = strategy["preferred_attributes"]
        
        # 价格偏好
        if "price_sensitivity" in strategy:
            price_pref = strategy["price_sensitivity"]
            if price_pref == "budget":
                preferences["price_range"] = {"max": 100}
            elif price_pref == "premium":
                preferences["price_range"] = {"min": 200}
            elif price_pref == "mid-range":
                preferences["price_range"] = {"min": 50, "max": 200}
        
        # 关键词提取
        keywords = []
        if "focus_keywords" in strategy:
            keywords.extend(strategy["focus_keywords"])
        
        # 从描述中提取关键词（简单正则；生产可替换为更健壮的NLP方法）
        description = strategy_json.get("user_intent_analysis", {}).get("description", "")
        if description:
            extracted = re.findall(r'[\u4e00-\u9fff\w]{2,}', description)
            keywords.extend(extracted)
        
        if keywords:
            preferences["keywords"] = list(set(keywords))  # 去重
        
        return preferences

    def _match_categories(self, item_category: str, preferred_categories: List[str]) -> float:
        """分类匹配评分。
        返回1.0表示匹配，0.0表示不匹配；采用包含式大小写不敏感匹配。
        """
        if not item_category or not preferred_categories:
            return 0.0
        
        item_category = item_category.lower()
        for pref_cat in preferred_categories:
            if pref_cat.lower() in item_category or item_category in pref_cat.lower():
                return 1.0
        
        return 0.0

    def _match_tags(self, item_tags: List[str], preferred_tags: List[str]) -> float:
        """标签匹配评分，使用 Jaccard 相似度(交集/并集)。"""
        if not item_tags or not preferred_tags:
            return 0.0
        
        item_tags_lower = [tag.lower() for tag in item_tags]
        preferred_tags_lower = [tag.lower() for tag in preferred_tags]
        
        intersection = set(item_tags_lower) & set(preferred_tags_lower)
        if not intersection:
            return 0.0
        
        # Jaccard相似度 = |A∩B| / |A∪B|
        union = set(item_tags_lower) | set(preferred_tags_lower)
        return len(intersection) / len(union)

    def _match_price_range(self, item_price: float, price_range: Dict[str, float]) -> float:
        """价格范围匹配评分。
        在[min,max]内返回1.0；否则按距离边界的相对距离线性衰减。
        """
        min_price = price_range.get("min", 0)
        max_price = price_range.get("max", float('inf'))
        
        if min_price <= item_price <= max_price:
            return 1.0
        
        # 部分匹配：距离范围越近分数越高
        if item_price < min_price:
            distance = min_price - item_price
            return max(0.0, 1.0 - distance / max(min_price, 1e-6))
        else:  # item_price > max_price
            distance = item_price - max_price
            return max(0.0, 1.0 - distance / max(max_price, 1e-6))

    def _match_keywords(self, item_text: str, keywords: List[str]) -> float:
        """关键词匹配评分：出现比例(min(命中数/关键词数, 1.0))。"""
        if not item_text or not keywords:
            return 0.0
        
        item_text_lower = item_text.lower()
        matches = 0
        
        for keyword in keywords:
            if keyword.lower() in item_text_lower:
                matches += 1
        
        return min(matches / len(keywords), 1.0)





if __name__ == "__main__":
    # 保留原有测试代码（若有），此处省略...
    pass