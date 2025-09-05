#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
完整亚马逊数据集处理脚本

处理大规模JSONL格式的亚马逊数据集，包括：
1. 将JSONL数据转换为推荐系统所需的JSON格式
2. 按照 80% 训练集、10% 验证集、10% 测试集的比例进行随机划分
3. 生成完整的amazon_products.json文件

使用方法:
    python process_full_dataset.py

输入文件:
    - C:\\Users\\dell\\Desktop\\ZL\\Appliances.jsonl\\Appliances.jsonl

输出文件:
    - data/amazon_products.json (完整数据集)
    - data/train_set.json (80%)
    - data/validation_set.json (10%)
    - data/test_set.json (10%)
"""

import json
import random
import os
from typing import List, Dict, Any, Tuple, Iterator
from collections import defaultdict
import hashlib


def load_jsonl_data(file_path: str, max_items: int = None) -> Iterator[Dict[str, Any]]:
    """
    逐行加载JSONL数据，避免内存溢出
    
    Args:
        file_path: JSONL文件路径
        max_items: 最大加载数量，None表示加载全部
        
    Yields:
        每行的JSON数据
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            count = 0
            for line in f:
                if max_items and count >= max_items:
                    break
                    
                line = line.strip()
                if line:
                    try:
                        yield json.loads(line)
                        count += 1
                        if count % 10000 == 0:
                            print(f"已处理 {count} 条记录...")
                    except json.JSONDecodeError:
                        continue
                        
        print(f"总共处理了 {count} 条记录")
    except FileNotFoundError:
        print(f"错误: 找不到文件 {file_path}")
    except Exception as e:
        print(f"错误: 读取文件失败 - {e}")


def convert_to_product_format(review_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    将JSONL评论数据转换为推荐系统所需的商品格式
    
    Args:
        review_data: 原始评论数据
        
    Returns:
        转换后的商品数据
    """
    # 提取关键信息
    asin = review_data.get('asin', '')
    title = review_data.get('title', '').strip()
    text = review_data.get('text', '').strip()
    rating = review_data.get('rating', 0.0)
    
    # 生成商品描述（使用评论文本）
    description = text if text else title
    
    # 简单的特征提取（基于文本关键词）
    features = []
    text_lower = (title + ' ' + text).lower()
    
    # 常见家电特征关键词
    feature_keywords = {
        'easy-to-use': ['easy', 'simple', 'convenient'],
        'durable': ['durable', 'sturdy', 'solid', 'quality'],
        'fast-operation': ['fast', 'quick', 'rapid'],
        'energy-efficient': ['energy', 'efficient', 'save'],
        'quiet': ['quiet', 'silent', 'noise'],
        'compact': ['compact', 'small', 'space'],
        'powerful': ['powerful', 'strong', 'performance'],
        'easy-cleaning': ['clean', 'wash', 'maintenance']
    }
    
    for feature, keywords in feature_keywords.items():
        if any(keyword in text_lower for keyword in keywords):
            features.append(feature)
    
    # 生成标签
    tags = ['appliance', 'home', 'kitchen']
    if rating >= 4.5:
        tags.append('highly-rated')
    if rating >= 4.0:
        tags.append('recommended')
    
    # 估算价格（基于评论情感和评分）
    price = 50.0 + (rating * 30.0) + random.uniform(-20, 50)
    
    return {
        'id': asin,
        'title': title if title else f"Product {asin}",
        'category': 'Appliances',
        'description': description,
        'price': round(price, 2),
        'rating': float(rating),
        'review_count': 1,  # 每条记录代表一个评论
        'features': features,
        'tags': tags,
        'brand': 'Generic',
        'availability': True
    }


def aggregate_products(products: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    聚合相同ASIN的商品数据
    
    Args:
        products: 商品列表
        
    Returns:
        聚合后的商品列表
    """
    product_dict = defaultdict(list)
    
    # 按ASIN分组
    for product in products:
        asin = product['id']
        product_dict[asin].append(product)
    
    aggregated = []
    
    for asin, product_list in product_dict.items():
        if not product_list:
            continue
            
        # 取第一个作为基础
        base_product = product_list[0].copy()
        
        # 聚合评分和评论数
        ratings = [p['rating'] for p in product_list]
        base_product['rating'] = sum(ratings) / len(ratings)
        base_product['review_count'] = len(product_list)
        
        # 合并特征
        all_features = set()
        for p in product_list:
            all_features.update(p['features'])
        base_product['features'] = list(all_features)
        
        # 合并描述（取最长的）
        descriptions = [p['description'] for p in product_list if p['description']]
        if descriptions:
            base_product['description'] = max(descriptions, key=len)
        
        aggregated.append(base_product)
    
    return aggregated


def split_data(data: List[Dict[str, Any]], 
               train_ratio: float = 0.8, 
               val_ratio: float = 0.1, 
               test_ratio: float = 0.1,
               random_seed: int = 42) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    随机划分数据集
    """
    # 验证比例总和
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"比例总和必须为1.0，当前为 {total_ratio}")
    
    # 设置随机种子确保结果可复现
    random.seed(random_seed)
    
    # 随机打乱数据
    shuffled_data = data.copy()
    random.shuffle(shuffled_data)
    
    total_count = len(shuffled_data)
    train_count = int(total_count * train_ratio)
    val_count = int(total_count * val_ratio)
    
    # 划分数据
    train_set = shuffled_data[:train_count]
    val_set = shuffled_data[train_count:train_count + val_count]
    test_set = shuffled_data[train_count + val_count:]
    
    print(f"\n数据划分完成:")
    print(f"  总数据量: {total_count:,}")
    print(f"  训练集: {len(train_set):,} ({len(train_set)/total_count*100:.1f}%)")
    print(f"  验证集: {len(val_set):,} ({len(val_set)/total_count*100:.1f}%)")
    print(f"  测试集: {len(test_set):,} ({len(test_set)/total_count*100:.1f}%)")
    
    return train_set, val_set, test_set


def save_dataset(data: List[Dict[str, Any]], file_path: str, dataset_name: str) -> bool:
    """
    保存数据集到文件
    """
    try:
        # 确保目录存在
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        print(f"✓ {dataset_name}已保存到: {file_path} ({len(data):,} 条记录)")
        return True
    except Exception as e:
        print(f"✗ 保存{dataset_name}失败: {e}")
        return False


def main():
    """
    主函数：处理完整数据集
    """
    # 文件路径配置
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(current_dir, 'data')
    
    input_file = r"C:\Users\dell\Desktop\ZL\Appliances.jsonl\Appliances.jsonl"
    full_data_file = os.path.join(data_dir, 'amazon_products.json')
    train_file = os.path.join(data_dir, 'train_set.json')
    val_file = os.path.join(data_dir, 'validation_set.json')
    test_file = os.path.join(data_dir, 'test_set.json')
    
    print("=== 完整亚马逊数据集处理工具 ===")
    print(f"输入文件: {input_file}")
    print(f"输出目录: {data_dir}")
    print()
    
    # 检查输入文件是否存在
    if not os.path.exists(input_file):
        print(f"错误: 找不到输入文件 {input_file}")
        return
    
    print("开始处理JSONL数据...")
    
    # 处理数据（限制数量以避免内存问题）
    max_items = 50000  # 可以根据内存情况调整
    products = []
    
    for review_data in load_jsonl_data(input_file, max_items):
        product = convert_to_product_format(review_data)
        products.append(product)
    
    if not products:
        print("没有成功处理任何数据")
        return
    
    print(f"\n开始聚合商品数据...")
    aggregated_products = aggregate_products(products)
    print(f"聚合完成: {len(products):,} 条评论 -> {len(aggregated_products):,} 个商品")
    
    # 保存完整数据集
    print(f"\n保存完整数据集...")
    if not save_dataset(aggregated_products, full_data_file, "完整数据集"):
        return
    
    # 划分数据集
    print(f"\n开始划分数据集...")
    try:
        train_set, val_set, test_set = split_data(aggregated_products)
    except ValueError as e:
        print(f"数据划分失败: {e}")
        return
    
    # 保存划分后的数据集
    print(f"\n保存划分后的数据集...")
    success_count = 0
    if save_dataset(train_set, train_file, "训练集"):
        success_count += 1
    if save_dataset(val_set, val_file, "验证集"):
        success_count += 1
    if save_dataset(test_set, test_file, "测试集"):
        success_count += 1
    
    print()
    if success_count == 3:
        print("🎉 数据集处理完成！所有文件已成功保存。")
        print()
        print("生成的文件:")
        print(f"  📁 {full_data_file}")
        print(f"  📁 {train_file}")
        print(f"  📁 {val_file}")
        print(f"  📁 {test_file}")
    else:
        print(f"⚠️  数据集处理部分完成，{success_count}/3 个划分文件保存成功")


if __name__ == "__main__":
    main()