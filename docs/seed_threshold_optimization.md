# 种子样本阈值优化方案

## 概述

本文档详细说明对比特征模型分类识别中，为每条种子样本独立优化阈值的方法和实现。

## 核心思想

传统的阈值优化方案是为整个类别设置统一阈值，但这存在问题：
- 同一类别下的每条种子样本可能覆盖不同类型的文本，是保证准确率的关键
- 单一阈值无法平衡所有种子样本的准确率和召回率

本方案为**每条种子样本独立设置阈值**，核心思想：
1. 搭建大规模文本检索库（百万-千万级）
2. 每条种子样本在检索库上做 top-k 召回
3. 分析召回样本的标签准确率
4. 当准确率 ≥ 95% 时扩大 k，直到降至 ~90% 时确定阈值
5. 将第 k 个召回样本的相似度作为该种子样本的阈值

## 技术要点

### 1. 大规模检索库构建

**要求**：
- 规模：百万至千万级文本样本
- 多样性：覆盖实际场景中的文本分布
- 标签完整性：每条样本都带有标签信息

**实现**：
```python
from src.retrieval.large_scale_index import LargeScaleIndexManager

# 创建大规模索引
index_manager = LargeScaleIndexManager(
    dimension=768,           # 向量维度
    index_type="IVFPQ",      # 索引类型
    n_list=4096,             # 倒排列表数
    n_probe=128,             # 搜索时访问的倒排列表数
    m=64,                    # 子向量数（PQ）
    n_bits=8                 # 每个子向量的比特数
)

# 构建索引
index_manager.build_index(corpus_embeddings)
```

### 2. 种子样本阈值优化算法

**算法流程**：
```
对于每条种子样本：
    1. 初始化 k = min_k
    2. 检索 top-k 最相似的样本
    3. 计算召回样本的标签准确率
    4. 如果准确率 >= 95%：
        - 记录当前阈值
        - k += k_step
        - 返回步骤 2
    5. 如果准确率在 [90%, 95%]：
        - 将第 k 个样本的相似度作为阈值
        - 结束优化
    6. 如果准确率 < 90%：
        - 使用上一次的阈值
        - 结束优化
```

### 3. 阈值注册表

**功能**：
- 存储每条种子样本的阈值
- 支持按标签查询阈值统计
- 持久化到文件，支持加载

## 使用方法

### 快速开始

1. **运行快速测试**（模拟数据）：
```bash
cd contrastive-text-classifier
source .venv/bin/activate
python scripts/quick_test_seed_threshold.py
```

2. **运行完整实验**（需要真实数据）：
```bash
python scripts/05_seed_threshold_optimization.py \
    --model bge-small-zh \
    --corpus-size 50000 \
    --seed-size 1000 \
    --output experiments/seed_threshold
```

## 项目结构

核心模块：
- `src/threshold/seed_optimizer.py`: 种子样本阈值优化器
- `src/threshold/registry.py`: 阈值注册表与持久化
- `src/retrieval/large_scale_index.py`: 大规模检索库管理器

实验脚本：
- `scripts/05_seed_threshold_optimization.py`: 完整实验脚本
- `scripts/quick_test_seed_threshold.py`: 快速测试脚本

## 关键优势

1. **精细化阈值管理**：每条种子样本独立阈值，避免单一阈值问题
2. **自适应阈值确定**：基于真实检索数据动态确定阈值
3. **可扩展性**：支持百万级检索库，支持 GPU 加速
