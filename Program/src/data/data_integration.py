import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import pandas as pd
from pathlib import Path
from typing import List, Dict
import logging
from data_processor import AmazonDataProcessor
from retrieval.vector_search import VectorSearchEngine

class DataIntegrator:
    """数据集成器，将亚马逊数据集成到推荐系统"""
    
    def __init__(self, vector_engine: VectorSearchEngine):
        self.vector_engine = vector_engine
        self.logger = logging.getLogger(__name__)
        
    def convert_to_recommendation_format(self, products_df: pd.DataFrame) -> List[Dict]:
        """将商品数据转换为推荐系统格式
        
        Args:
            products_df: 商品DataFrame
            
        Returns:
            推荐系统格式的商品列表
        """
        items = []
        
        for _, product in products_df.iterrows():
            # 根据评分确定价格区间（模拟）
            avg_rating = product.get('avg_rating', 3.0)
            if avg_rating >= 4.5:
                price_range = [50, 200]  # 高评分商品价格较高
            elif avg_rating >= 4.0:
                price_range = [30, 150]
            elif avg_rating >= 3.5:
                price_range = [20, 100]
            else:
                price_range = [10, 80]
            
            # 从描述中提取关键特征
            description = product.get('description', '')
            features = self._extract_features_from_description(description)
            
            item = {
                "id": product['asin'],
                "title": product.get('title', f"Appliance {product['asin']}"),
                "category": "Appliances",
                "description": description[:500] if description else f"High-quality appliance with {product.get('review_count', 0)} customer reviews",
                "price": price_range[0] + (price_range[1] - price_range[0]) * (avg_rating / 5.0),
                "rating": avg_rating,
                "review_count": product.get('review_count', 0),
                "features": features,
                "tags": self._generate_tags(avg_rating, product.get('review_count', 0)),
                "brand": "Generic",  # 亚马逊数据集中没有品牌信息
                "availability": True
            }
            items.append(item)
            
        self.logger.info(f"转换了 {len(items)} 个商品到推荐格式")
        return items
    
    def _extract_features_from_description(self, description: str) -> List[str]:
        """从描述中提取特征关键词"""
        if not description:
            return ["reliable", "quality"]
            
        # 常见的家电特征关键词
        feature_keywords = {
            "easy": "easy-to-use",
            "install": "easy-installation", 
            "clean": "easy-cleaning",
            "quiet": "quiet-operation",
            "energy": "energy-efficient",
            "durable": "durable",
            "compact": "space-saving",
            "powerful": "high-performance",
            "fast": "fast-operation",
            "safe": "safety-features",
            "smart": "smart-features",
            "automatic": "automatic-operation",
            "filter": "filtration-system",
            "stainless": "stainless-steel",
            "digital": "digital-display",
            "remote": "remote-control"
        }
        
        description_lower = description.lower()
        features = []
        
        for keyword, feature in feature_keywords.items():
            if keyword in description_lower:
                features.append(feature)
                
        # 如果没有找到特征，添加默认特征
        if not features:
            features = ["reliable", "quality"]
            
        return features[:5]  # 最多5个特征
    
    def _generate_tags(self, rating: float, review_count: int) -> List[str]:
        """根据评分和评论数生成标签"""
        tags = []
        
        if rating >= 4.5:
            tags.append("highly-rated")
        if rating >= 4.0:
            tags.append("recommended")
        if review_count >= 50:
            tags.append("popular")
        if review_count >= 100:
            tags.append("bestseller")
        if rating >= 4.0 and review_count >= 20:
            tags.append("trusted")
            
        # 添加类别标签
        tags.extend(["appliance", "home", "kitchen"])
        
        return tags
    
    def integrate_amazon_data(self, data_path: str, limit: int = 1000):
        """集成亚马逊数据到推荐系统
        
        Args:
            data_path: 数据文件路径
            limit: 处理的数据条数限制
        """
        self.logger.info(f"开始集成亚马逊数据，限制 {limit} 条记录")
        
        # 1. 处理原始数据
        processor = AmazonDataProcessor(data_path)
        reviews = processor.load_reviews(limit=limit)
        
        if not reviews:
            self.logger.error("无法加载数据")
            return False
            
        # 2. 提取商品信息
        products_df = processor.extract_products(reviews)
        
        # 3. 过滤有效商品（至少有3个评论）
        valid_products = products_df[products_df['review_count'] >= 3]
        self.logger.info(f"过滤后有效商品数: {len(valid_products)}")
        
        # 4. 转换为推荐格式
        items = self.convert_to_recommendation_format(valid_products)
        
        # 5. 添加到向量检索引擎
        # 转换格式以匹配VectorSearchEngine的add_items方法
        vector_items = []
        for item in items:
            vector_item = {
                "item_id": item['id'],
                "title": item['title'],
                "description": item['description'],
                "category": item['category'],
                "tags": item['tags']
            }
            vector_items.append(vector_item)
        
        try:
            self.vector_engine.add_items(vector_items)
            self.logger.info(f"成功添加 {len(vector_items)} 个商品到向量检索引擎")
        except Exception as e:
            self.logger.error(f"批量添加商品失败: {e}")
            return False
        
        # 6. 保存商品数据
        self._save_items_data(items)
        
        return True
    
    def _save_items_data(self, items: List[Dict]):
        """保存商品数据到JSON文件"""
        output_path = Path("data/amazon_products.json")
        output_path.parent.mkdir(exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(items, f, indent=2, ensure_ascii=False)
            
        self.logger.info(f"商品数据已保存到 {output_path}")

def main():
    """主函数，演示数据集成流程"""
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    print("=== 亚马逊数据集成到推荐系统 ===")
    
    # 初始化向量检索引擎
    print("初始化向量检索引擎...")
    vector_engine = VectorSearchEngine()
    
    # 初始化数据集成器
    integrator = DataIntegrator(vector_engine)
    
    # 集成数据
    data_path = "C:/Users/dell/Desktop/ZL/Appliances.jsonl/Appliances.jsonl"
    print(f"开始集成数据: {data_path}")
    
    success = integrator.integrate_amazon_data(data_path, limit=500)  # 先处理500条测试
    
    if success:
        print("\n数据集成完成！")
        
        # 测试搜索功能
        print("\n测试搜索功能:")
        test_queries = [
            "high quality kitchen appliance",
            "easy to install filter",
            "durable and reliable product"
        ]
        
        for query in test_queries:
            print(f"\n搜索: '{query}'")
            results = vector_engine.search(query, top_k=3)
            for i, result in enumerate(results, 1):
                metadata = result.get('metadata', {})
                title = metadata.get('title', 'Unknown')
                score = result.get('score', 0.0)
                print(f"  {i}. {title} (相似度: {score:.3f})")
    else:
        print("数据集成失败！")

if __name__ == "__main__":
    main()