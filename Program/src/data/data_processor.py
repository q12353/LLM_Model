import json
import pandas as pd
from typing import Dict, List, Optional
import logging
from pathlib import Path

class AmazonDataProcessor:
    """亚马逊数据集处理器，用于解析和预处理评论数据"""
    
    def __init__(self, data_path: str):
        self.data_path = Path(data_path)
        self.logger = logging.getLogger(__name__)
        
    def load_reviews(self, limit: Optional[int] = None) -> List[Dict]:
        """加载评论数据
        
        Args:
            limit: 限制加载的数据条数，用于测试
            
        Returns:
            评论数据列表
        """
        reviews = []
        try:
            with open(self.data_path, 'r', encoding='utf-8') as f:
                for i, line in enumerate(f):
                    if limit and i >= limit:
                        break
                    try:
                        review = json.loads(line.strip())
                        reviews.append(review)
                    except json.JSONDecodeError as e:
                        self.logger.warning(f"跳过无效JSON行 {i+1}: {e}")
                        continue
        except FileNotFoundError:
            self.logger.error(f"数据文件未找到: {self.data_path}")
            return []
        
        self.logger.info(f"成功加载 {len(reviews)} 条评论数据")
        return reviews
    
    def extract_products(self, reviews: List[Dict]) -> pd.DataFrame:
        """从评论中提取商品信息
        
        Args:
            reviews: 评论数据列表
            
        Returns:
            商品信息DataFrame
        """
        products = {}
        
        for review in reviews:
            asin = review.get('asin')
            parent_asin = review.get('parent_asin', asin)
            
            if parent_asin not in products:
                products[parent_asin] = {
                    'asin': parent_asin,
                    'title': review.get('title', ''),
                    'category': 'Appliances',  # 当前数据集类别
                    'avg_rating': 0.0,
                    'review_count': 0,
                    'total_rating': 0.0,
                    'descriptions': []  # 收集所有评论文本作为商品描述
                }
            
            # 更新评分统计
            rating = review.get('rating', 0)
            products[parent_asin]['total_rating'] += rating
            products[parent_asin]['review_count'] += 1
            
            # 收集评论文本
            text = review.get('text', '')
            if text and len(text) > 10:  # 过滤太短的评论
                products[parent_asin]['descriptions'].append(text)
        
        # 计算平均评分和合并描述
        for product in products.values():
            if product['review_count'] > 0:
                product['avg_rating'] = product['total_rating'] / product['review_count']
            # 合并前5条最长的评论作为商品描述
            descriptions = sorted(product['descriptions'], key=len, reverse=True)[:5]
            product['description'] = ' '.join(descriptions)
            
            # 清理临时字段
            del product['total_rating']
            del product['descriptions']
        
        df = pd.DataFrame(list(products.values()))
        self.logger.info(f"提取到 {len(df)} 个商品")
        return df
    
    def extract_user_interactions(self, reviews: List[Dict]) -> pd.DataFrame:
        """提取用户交互数据
        
        Args:
            reviews: 评论数据列表
            
        Returns:
            用户交互DataFrame
        """
        interactions = []
        
        for review in reviews:
            interaction = {
                'user_id': review.get('user_id'),
                'asin': review.get('parent_asin', review.get('asin')),
                'rating': review.get('rating', 0),
                'timestamp': review.get('timestamp', 0),
                'verified_purchase': review.get('verified_purchase', False),
                'helpful_vote': review.get('helpful_vote', 0),
                'review_text': review.get('text', ''),
                'review_title': review.get('title', '')
            }
            interactions.append(interaction)
        
        df = pd.DataFrame(interactions)
        # 转换时间戳
        df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms')
        
        self.logger.info(f"提取到 {len(df)} 条用户交互记录")
        return df
    
    def get_user_statistics(self, interactions_df: pd.DataFrame) -> pd.DataFrame:
        """获取用户统计信息
        
        Args:
            interactions_df: 用户交互DataFrame
            
        Returns:
            用户统计DataFrame
        """
        user_stats = interactions_df.groupby('user_id').agg({
            'rating': ['count', 'mean', 'std'],
            'verified_purchase': 'sum',
            'helpful_vote': 'sum',
            'datetime': ['min', 'max']
        }).round(2)
        
        # 扁平化列名
        user_stats.columns = ['_'.join(col).strip() for col in user_stats.columns]
        user_stats = user_stats.reset_index()
        
        # 重命名列
        user_stats.rename(columns={
            'rating_count': 'total_reviews',
            'rating_mean': 'avg_rating',
            'rating_std': 'rating_std',
            'verified_purchase_sum': 'verified_purchases',
            'helpful_vote_sum': 'total_helpful_votes',
            'datetime_min': 'first_review_date',
            'datetime_max': 'last_review_date'
        }, inplace=True)
        
        self.logger.info(f"生成 {len(user_stats)} 个用户的统计信息")
        return user_stats
    
    def save_processed_data(self, products_df: pd.DataFrame, 
                          interactions_df: pd.DataFrame,
                          user_stats_df: pd.DataFrame,
                          output_dir: str = "data"):
        """保存处理后的数据
        
        Args:
            products_df: 商品数据
            interactions_df: 交互数据
            user_stats_df: 用户统计数据
            output_dir: 输出目录
        """
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # 保存为CSV和JSON格式
        products_df.to_csv(output_path / 'products.csv', index=False)
        products_df.to_json(output_path / 'products.json', orient='records', indent=2)
        
        interactions_df.to_csv(output_path / 'interactions.csv', index=False)
        
        user_stats_df.to_csv(output_path / 'user_stats.csv', index=False)
        
        self.logger.info(f"数据已保存到 {output_path}")

def main():
    """主函数，演示数据处理流程"""
    logging.basicConfig(level=logging.INFO)
    
    # 初始化处理器
    data_path = "C:/Users/dell/Desktop/ZL/Appliances.jsonl/Appliances.jsonl"
    processor = AmazonDataProcessor(data_path)
    
    # 加载数据（先加载1000条测试）
    print("正在加载评论数据...")
    reviews = processor.load_reviews(limit=1000)
    
    if not reviews:
        print("未能加载数据，请检查文件路径")
        return
    
    # 提取商品信息
    print("正在提取商品信息...")
    products_df = processor.extract_products(reviews)
    
    # 提取用户交互
    print("正在提取用户交互数据...")
    interactions_df = processor.extract_user_interactions(reviews)
    
    # 生成用户统计
    print("正在生成用户统计信息...")
    user_stats_df = processor.get_user_statistics(interactions_df)
    
    # 保存数据
    print("正在保存处理后的数据...")
    processor.save_processed_data(products_df, interactions_df, user_stats_df)
    
    # 显示统计信息
    print(f"\n数据处理完成！")
    print(f"商品数量: {len(products_df)}")
    print(f"用户数量: {len(user_stats_df)}")
    print(f"交互记录: {len(interactions_df)}")
    print(f"平均评分: {interactions_df['rating'].mean():.2f}")
    
    # 显示示例数据
    print("\n商品示例:")
    print(products_df[['asin', 'avg_rating', 'review_count']].head())
    
    print("\n用户统计示例:")
    print(user_stats_df[['user_id', 'total_reviews', 'avg_rating']].head())

if __name__ == "__main__":
    main()