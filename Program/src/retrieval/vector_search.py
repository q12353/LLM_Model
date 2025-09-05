"""
基于 FAISS 的向量检索模块：项目嵌入与相似度搜索

核心点与语法说明：
- try/except 条件依赖：优先导入 faiss，不可用则回退到 numpy 实现(NumpyFlatIndex)。
- typing 注解：List/Dict/Tuple/Optional 用于静态提示，不影响运行时；
- 类成员初始化：在 __init__ 中建立 encoder/index/映射表等属性；
- 方法职责：add_items(建库) / search(查询) / save_index & load_index(持久化)；
- 打印信息：辅助调试，生产可换为日志；
- 本文件仅添加注释，不改变任何业务逻辑与返回结构。
"""
# 基于FAISS的向量检索模块：项目嵌入与相似度搜索
import os
import json
import numpy as np
# 尝试导入 faiss，不可用时回退到 numpy 实现
try:
    import faiss  # type: ignore
    HAS_FAISS = True
except Exception:
    faiss = None  # type: ignore
    HAS_FAISS = False

from typing import List, Dict, Tuple, Optional


class NumpyFlatIndex:
    """在无法安装 FAISS 的环境中使用的简易内积检索索引（仅支持 add/search）。
    
    设计思路：
    - 使用一个二维 numpy 数组保存所有向量；
    - search 时计算 q @ embeddings.T 得到内积分数；
    - 行为上尽量模拟 FAISS 的接口（返回 scores 与 indices），以便调用方无感知切换。
    """
    def __init__(self, dimension: int):
        self.dimension = dimension
        self._embeddings = np.zeros((0, dimension), dtype=np.float32)

    @property
    def ntotal(self) -> int:
        # 返回当前已添加向量的数量
        return int(self._embeddings.shape[0])

    def add(self, vecs: np.ndarray):
        # 追加新向量到索引；确保维度匹配
        if vecs.ndim != 2 or vecs.shape[1] != self.dimension:
            raise ValueError("向量维度不匹配")
        self._embeddings = np.vstack([self._embeddings, vecs.astype(np.float32)])

    def search(self, q: np.ndarray, top_k: int):
        # 简化版内积搜索：q 形状为(1, d)
        if self.ntotal == 0:
            # 与 FAISS 接口保持一致，返回 -1 占位
            return np.array([[0.0] * top_k], dtype=np.float32), np.array([[-1] * top_k], dtype=np.int64)
        # q: (1, d)
        q = q.astype(np.float32)
        # 计算内积分数 (N,)
        scores = (q @ self._embeddings.T)[0]
        if top_k > self.ntotal:
            top_k = self.ntotal
        # 先用 argpartition 选出前 top_k，再做局部排序
        idxs = np.argpartition(-scores, top_k - 1)[:top_k]
        idxs = idxs[np.argsort(-scores[idxs])]
        top_scores = scores[idxs]
        # 输出形状与 FAISS 对齐
        return top_scores[None, :], idxs.astype(np.int64)[None, :]


class VectorSearchEngine:
    """基于FAISS和Sentence-Transformers的向量检索引擎。
    
    主要成员：
    - encoder: 句向量编码器（SentenceTransformer）；
    - index: 向量索引（FAISS 或 NumpyFlatIndex）；
    - items_metadata: 保存 item_id -> 元数据 的字典；
    - index_to_item_id: FAISS 行号 -> item_id 的映射（便于从检索结果索引反查到物品ID）。
    """
    
    def __init__(self, embedding_model: str = "BAAI/bge-small-zh-v1.5", index_type: str = "flat"):
        """
        初始化向量搜索引擎。
        
        Args:
            embedding_model: 嵌入模型名称，默认使用 bge-small-zh-v1.5（512维中文向量）
            index_type: FAISS索引类型，默认 'flat'（精确搜索）
        """
        self.embedding_model_name = embedding_model
        self.index_type = index_type
        self.encoder = None
        self.index = None
        self.items_metadata = {}  # {item_id: {title, desc, category, tags, ...}}
        self.index_to_item_id = {}  # FAISS index -> item_id 映射
        self.dimension = 512  # bge-small-zh-v1.5 的嵌入维度
        
        self._init_encoder()
    
    def _init_encoder(self):
        """初始化嵌入编码器。
        - 延迟导入 SentenceTransformer，避免未安装时模块导入失败；
        - 如果本地无模型会自动下载（需联网）；
        - 将编码维度写回 self.dimension，便于后续索引创建。
        """
        try:
            # 延迟导入，避免未安装时模块导入阶段失败
            from sentence_transformers import SentenceTransformer  # type: ignore
            # 本地加载，如果不存在则自动下载
            self.encoder = SentenceTransformer(self.embedding_model_name)
            self.dimension = self.encoder.get_sentence_embedding_dimension()
            print(f"向量编码器已加载: {self.embedding_model_name}, 维度: {self.dimension}")
        except Exception as e:
            # 失败时不抛出异常，允许上层以空引擎运行（/health 可暴露状态）
            print(f"向量编码器加载失败: {e}")
            self.encoder = None
    
    def _create_index(self):
        """创建索引：优先使用 FAISS，不可用则回退到 numpy 实现。"""
        if HAS_FAISS:
            if self.index_type == "flat":
                self.index = faiss.IndexFlatIP(self.dimension)  # 内积相似度
            elif self.index_type == "ivf":
                quantizer = faiss.IndexFlatIP(self.dimension)
                self.index = faiss.IndexIVFFlat(quantizer, self.dimension, 100)  # 100 centroids
            else:
                self.index = faiss.IndexFlatIP(self.dimension)
            print(f"FAISS索引已创建: {self.index_type}, 维度: {self.dimension}")
        else:
            # 回退索引：接口对齐 FAISS
            self.index = NumpyFlatIndex(self.dimension)
            print(f"使用Numpy回退索引: {self.index_type}, 维度: {self.dimension}")
    
    def add_items(self, items: List[Dict]):
        """
        批量添加项目到向量索引（建库）。
        
        Args:
            items: 项目列表，每个项目包含 {item_id, title, description, category, tags}
        
        步骤：
        1) 组装全文本 full_text（标题+描述+分类+标签）；
        2) 批量编码文本为向量；
        3) 创建索引（如未创建）；
        4) 向索引中 add 并更新 index_to_item_id 映射。
        """
        if not self.encoder:
            raise RuntimeError("嵌入编码器未初始化")
        
        if not self.index:
            self._create_index()
        
        texts = []
        item_ids = []
        
        for item in items:
            item_id = item.get("item_id")
            title = item.get("title", "")
            description = item.get("description", "")
            category = item.get("category", "")
            tags = item.get("tags", [])
            
            # 构建文本表示用于嵌入（标题+描述+分类+标签）
            tag_text = " ".join(tags) if isinstance(tags, list) else str(tags)
            full_text = f"{title} {description} {category} {tag_text}".strip()
            
            texts.append(full_text)
            item_ids.append(item_id)
            
            # 保存元数据（注意保留 full_text 便于关键字匹配）
            self.items_metadata[item_id] = {
                "title": title,
                "description": description,
                "category": category,
                "tags": tags,
                "full_text": full_text
            }
        
        # 批量编码（normalize_embeddings=True 以获得余弦相似度等效的单位向量）
        embeddings = self.encoder.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        
        # 添加到索引
        start_index = self.index.ntotal
        self.index.add(embeddings.astype(np.float32))
        
        # 更新索引映射：将新增的局部行号映射为 item_id
        for i, item_id in enumerate(item_ids):
            self.index_to_item_id[start_index + i] = item_id
        
        print(f"已添加 {len(items)} 个项目到向量索引，当前总数: {self.index.ntotal}")
    
    def search(self, query: str, top_k: int = 10, score_threshold: float = 0.0) -> List[Dict]:
        """
        向量相似度搜索。
        
        Args:
            query: 查询文本
            top_k: 返回Top-K结果
            score_threshold: 相似度阈值过滤
        
        Returns:
            List[Dict]: 包含 {item_id, score, metadata} 的结果列表
        """
        if not self.encoder or not self.index:
            return []
        
        if self.index.ntotal == 0:
            return []
        
        # 编码查询（单条），返回形状(1, d)
        query_embedding = self.encoder.encode([query], convert_to_numpy=True, normalize_embeddings=True)
        
        # 索引搜索：返回 scores(1, top_k) 与 indices(1, top_k)
        scores, indices = self.index.search(query_embedding.astype(np.float32), top_k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:  # 无效索引（仅在空库/回退时出现）
                continue
            
            if score < score_threshold:
                continue
            
            item_id = self.index_to_item_id.get(int(idx))
            if item_id and item_id in self.items_metadata:
                results.append({
                    "item_id": item_id,
                    "score": float(score),
                    "metadata": self.items_metadata[item_id]
                })
        
        return results
    
    def save_index(self, save_dir: str):
        """保存索引和元数据到本地（无 FAISS 时仅保存元数据）。"""
        os.makedirs(save_dir, exist_ok=True)
        
        # 保存 FAISS 索引文件（如可用）
        if HAS_FAISS and self.index and isinstance(self.index, faiss.Index):  # type: ignore[attr-defined]
            faiss.write_index(self.index, os.path.join(save_dir, "faiss.index"))
        
        # 保存元数据
        metadata_file = os.path.join(save_dir, "metadata.json")
        with open(metadata_file, 'w', encoding='utf-8') as f:
            json.dump({
                "items_metadata": self.items_metadata,
                "index_to_item_id": self.index_to_item_id,
                "dimension": self.dimension,
                "embedding_model": self.embedding_model_name
            }, f, ensure_ascii=False, indent=2)
        
        print(f"索引已保存到: {save_dir}")
    
    def load_index(self, save_dir: str):
        """从本地加载索引和元数据（无 FAISS 时仅加载元数据）。"""
        index_file = os.path.join(save_dir, "faiss.index")
        metadata_file = os.path.join(save_dir, "metadata.json")
        
        if HAS_FAISS and os.path.exists(index_file):
            self.index = faiss.read_index(index_file)
            print(f"FAISS索引已加载: {self.index.ntotal} 项目")
        elif not HAS_FAISS:
            # 在无 FAISS 环境中，如果需要手动恢复索引，可在添加 items 后自动构建
            if self.index is None:
                self.index = NumpyFlatIndex(self.dimension)
        
        if os.path.exists(metadata_file):
            with open(metadata_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.items_metadata = data.get("items_metadata", {})
                self.index_to_item_id = {int(k): v for k, v in data.get("index_to_item_id", {}).items()}
                self.dimension = data.get("dimension", 512)
            
            print(f"元数据已加载: {len(self.items_metadata)} 项目")


if __name__ == "__main__":
    # 简单自测：初始化向量搜索引擎
    engine = VectorSearchEngine()
    print(f"向量搜索引擎已初始化，维度: {engine.dimension}")
    print("注意：需要通过add_items()方法添加商品数据后才能进行搜索")