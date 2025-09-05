#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
亚马逊数据集划分脚本

将现有的亚马逊商品数据集按照 80% 训练集、10% 验证集、10% 测试集的比例进行随机划分。

使用方法:
    python split_dataset.py

输出文件:
    - data/train_set.json (80%)
    - data/validation_set.json (10%)
    - data/test_set.json (10%)
"""

import json
import random
import os
from typing import List, Dict, Any, Tuple


def load_amazon_data(file_path: str) -> List[Dict[str, Any]]:
    """
    加载亚马逊商品数据
    
    Args:
        file_path: 数据文件路径
        
    Returns:
        商品数据列表
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        print(f"成功加载 {len(data)} 个商品数据")
        return data
    except FileNotFoundError:
        print(f"错误: 找不到数据文件 {file_path}")
        return []
    except json.JSONDecodeError as e:
        print(f"错误: JSON解析失败 - {e}")
        return []


def split_data(data: List[Dict[str, Any]], 
               train_ratio: float = 0.8, 
               val_ratio: float = 0.1, 
               test_ratio: float = 0.1,
               random_seed: int = 42) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    随机划分数据集
    
    Args:
        data: 原始数据列表
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        test_ratio: 测试集比例
        random_seed: 随机种子，确保结果可复现
        
    Returns:
        (训练集, 验证集, 测试集) 元组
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
    
    # 对于小数据集，确保每个集合至少有1个样本
    if total_count < 10:
        print(f"警告: 数据量较小({total_count}个)，将采用最小分配策略")
        if total_count >= 3:
            # 至少保证每个集合有1个样本
            train_count = max(1, total_count - 2)
            val_count = 1
            test_count = 1
        else:
            # 数据太少，只分训练集和测试集
            train_count = max(1, total_count - 1)
            val_count = 0
            test_count = total_count - train_count
    else:
        # 正常按比例分配
        train_count = int(total_count * train_ratio)
        val_count = int(total_count * val_ratio)
        test_count = total_count - train_count - val_count
    
    # 划分数据
    train_set = shuffled_data[:train_count]
    val_set = shuffled_data[train_count:train_count + val_count]
    test_set = shuffled_data[train_count + val_count:]
    
    print(f"数据划分完成:")
    print(f"  总数据量: {total_count}")
    print(f"  训练集: {len(train_set)} ({len(train_set)/total_count*100:.1f}%)")
    print(f"  验证集: {len(val_set)} ({len(val_set)/total_count*100:.1f}%)")
    print(f"  测试集: {len(test_set)} ({len(test_set)/total_count*100:.1f}%)")
    
    return train_set, val_set, test_set


def save_dataset(data: List[Dict[str, Any]], file_path: str, dataset_name: str) -> bool:
    """
    保存数据集到文件
    
    Args:
        data: 要保存的数据
        file_path: 保存路径
        dataset_name: 数据集名称（用于日志）
        
    Returns:
        是否保存成功
    """
    try:
        # 确保目录存在
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        print(f"✓ {dataset_name}已保存到: {file_path}")
        return True
    except Exception as e:
        print(f"✗ 保存{dataset_name}失败: {e}")
        return False


def main():
    """
    主函数：执行数据集划分
    """
    # 文件路径配置
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(current_dir, 'data')
    
    input_file = os.path.join(data_dir, 'amazon_products.json')
    train_file = os.path.join(data_dir, 'train_set.json')
    val_file = os.path.join(data_dir, 'validation_set.json')
    test_file = os.path.join(data_dir, 'test_set.json')
    
    print("=== 亚马逊数据集划分工具 ===")
    print(f"输入文件: {input_file}")
    print(f"输出目录: {data_dir}")
    print()
    
    # 加载原始数据
    data = load_amazon_data(input_file)
    if not data:
        print("无法加载数据，程序退出")
        return
    
    # 划分数据集
    try:
        train_set, val_set, test_set = split_data(data)
    except ValueError as e:
        print(f"数据划分失败: {e}")
        return
    
    print()
    
    # 保存数据集
    success_count = 0
    if save_dataset(train_set, train_file, "训练集"):
        success_count += 1
    if save_dataset(val_set, val_file, "验证集"):
        success_count += 1
    if save_dataset(test_set, test_file, "测试集"):
        success_count += 1
    
    print()
    if success_count == 3:
        print("🎉 数据集划分完成！所有文件已成功保存。")
        print()
        print("生成的文件:")
        print(f"  📁 {train_file}")
        print(f"  📁 {val_file}")
        print(f"  📁 {test_file}")
    else:
        print(f"⚠️  数据集划分部分完成，{success_count}/3 个文件保存成功")


if __name__ == "__main__":
    main()