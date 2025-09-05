# 亚马逊数据集使用指南

## 概述

您已成功将亚马逊Appliances数据集集成到推荐系统中。本指南将详细说明如何使用这些数据来增强您的推荐系统功能。

## 数据集信息

- **数据源**: 亚马逊Appliances评论数据集
- **数据路径**: `C:\Users\dell\Desktop\ZL\Appliances.jsonl\Appliances.jsonl`
- **数据格式**: JSONL (每行一个JSON对象)
- **总记录数**: 约210万条评论记录
- **当前处理**: 已处理500条记录，提取8个有效商品

## 数据结构

### 原始数据字段
```json
{
  "rating": 5.0,
  "title": "Work great",
  "text": "work great. use a new one every month",
  "images": [],
  "asin": "B01N0TQ0OH",
  "parent_asin": "B01N0TQ0OH",
  "user_id": "AGKHLEW2SOWHNMFQIJGBECAF7INQ",
  "timestamp": 1519317108692,
  "helpful_vote": 0,
  "verified_purchase": true
}
```

### 处理后的商品格式
```json
{
  "id": "B01N0TQ0OH",
  "title": "Work great",
  "category": "Appliances",
  "description": "work great. use a new one every month...",
  "price": 156.8,
  "rating": 5.0,
  "review_count": 3,
  "features": ["reliable", "quality"],
  "tags": ["highly-rated", "recommended", "appliance", "home", "kitchen"],
  "brand": "Generic",
  "availability": true
}
```

## 使用方法

### 1. 数据处理脚本

#### 基础数据处理
```bash
# 运行数据处理器（单独处理数据）
python src/data/data_processor.py
```

#### 完整数据集成
```bash
# 运行数据集成器（处理并集成到推荐系统）
python src/data/data_integration.py
```

### 2. 自定义处理参数

您可以修改 `data_integration.py` 中的参数：

```python
# 修改处理的数据量
success = integrator.integrate_amazon_data(data_path, limit=1000)  # 处理1000条

# 修改商品过滤条件
valid_products = products_df[products_df['review_count'] >= 5]  # 至少5个评论
```

### 3. 在推荐系统中使用

#### API调用示例
```bash
# 启动推荐服务
python run_api.py

# 测试推荐API
curl -X POST "http://localhost:8000/recommend" \
  -H "Content-Type: application/json" \
  -d '{
    "user_query": "I need a high-quality kitchen appliance",
    "preferences": {
      "category": "Appliances",
      "price_range": [50, 200],
      "key_features": ["easy-to-use", "durable"]
    }
  }'
```

#### 前端界面使用
1. 打开 `http://localhost:8000` 或直接打开 `index.html`
2. 在搜索框中输入查询，如："high quality kitchen appliance"
3. 系统将返回相关的家电产品推荐

## 数据扩展

### 1. 处理更多数据

```python
# 处理完整数据集（注意：可能需要较长时间）
processor = AmazonDataProcessor(data_path)
reviews = processor.load_reviews()  # 不设置limit，处理全部数据
```

### 2. 添加其他类别数据

如果您下载了其他类别的亚马逊数据集：

```python
# 修改data_integration.py中的类别
item = {
    "category": "Electronics",  # 改为对应类别
    # ... 其他字段
}
```

### 3. 自定义特征提取

在 `data_integration.py` 中修改 `_extract_features_from_description` 方法：

```python
def _extract_features_from_description(self, description: str) -> List[str]:
    # 添加您自己的特征关键词
    custom_keywords = {
        "bluetooth": "wireless-connectivity",
        "waterproof": "water-resistant",
        # 添加更多关键词映射
    }
    # ... 特征提取逻辑
```

## 性能优化

### 1. 批量处理

对于大量数据，建议分批处理：

```python
batch_size = 1000
for i in range(0, total_records, batch_size):
    batch_reviews = processor.load_reviews(limit=batch_size, offset=i)
    # 处理批次数据
```

### 2. 索引优化

```python
# 使用IVF索引提高搜索速度（适用于大数据集）
vector_engine = VectorSearchEngine(index_type="ivf")
```

### 3. 内存管理

```python
# 处理大数据集时，定期清理内存
import gc
gc.collect()
```

## 数据质量控制

### 1. 评论过滤

```python
# 过滤低质量评论
valid_reviews = [
    review for review in reviews 
    if len(review.get('text', '')) > 10  # 评论长度大于10字符
    and review.get('verified_purchase', False)  # 已验证购买
]
```

### 2. 商品去重

```python
# 基于parent_asin去重
unique_products = products_df.drop_duplicates(subset=['asin'])
```

## 监控和日志

### 1. 启用详细日志

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

### 2. 数据统计

```python
# 查看处理统计
print(f"商品数量: {len(products_df)}")
print(f"平均评分: {interactions_df['rating'].mean():.2f}")
print(f"评论总数: {len(interactions_df)}")
```

## 故障排除

### 常见问题

1. **内存不足**: 减少 `limit` 参数值
2. **编码错误**: 确保文件编码为UTF-8
3. **向量维度不匹配**: 检查embedding模型配置
4. **搜索结果为空**: 检查数据是否正确加载到向量索引

### 调试命令

```python
# 检查向量引擎状态
print(f"索引中的项目数: {vector_engine.index.ntotal}")
print(f"元数据项目数: {len(vector_engine.items_metadata)}")

# 测试搜索
results = vector_engine.search("test query", top_k=5)
print(f"搜索结果数: {len(results)}")
```

## 下一步建议

1. **扩展数据集**: 下载并集成更多类别的亚马逊数据
2. **优化特征工程**: 改进商品特征提取算法
3. **用户行为建模**: 利用用户交互数据构建用户画像
4. **A/B测试**: 对比不同推荐策略的效果
5. **实时更新**: 实现增量数据更新机制

## 联系支持

如果您在使用过程中遇到问题，请检查：
1. 数据文件路径是否正确
2. 依赖包是否完整安装
3. 系统内存是否充足
4. 网络连接是否正常（用于下载模型）

---

**注意**: 本指南基于当前的数据处理脚本和推荐系统架构。如果您修改了系统结构，请相应调整使用方法。