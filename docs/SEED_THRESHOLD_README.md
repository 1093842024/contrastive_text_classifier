# 种子样本阈值优化实现

## 项目概述

本项目实现了对比特征模型分类识别中的**种子样本阈值优化方案**，为每条种子样本独立优化阈值，而非使用统一阈值。

## 核心特性

✅ **独立阈值优化**：每条种子样本都有独立的识别阈值  
✅ **自适应阈值确定**：基于检索分析自动确定最优阈值  
✅ **大规模检索支持**：支持百万至千万级大规模文本库  
✅ **高准确率保证**：优化后的阈值准确率目标在 90%-95% 区间  
✅ **易于使用**：提供完整的实验脚本和详细文档  

## 方案原理

### 核心思想

在对比特征模型分类中，传统的统一阈值方案存在以下问题：
- 同一标签下不同种子样本覆盖不同类型文本
- 单一阈值难以平衡所有种子样本的准确率和召回率

本方案为**每条种子样本独立优化阈值**：
1. 搭建大规模文本检索库（百万-千万级）
2. 每条种子样本在检索库上做 top-k 召回
3. 分析召回样本的标签准确率
4. 当准确率 ≥ 95% 时扩大 k，直到降至 ~90% 时确定阈值
5. 将第 k 个召回样本的相似度作为该种子样本的阈值

### 优化算法

```
对于每条种子样本：
    1. 初始化 k = min_k（如10）
    2. 在检索库中召回 top-k 样本
    3. 计算召回样本的准确率（与种子标签相同的比例）
    4. 如果准确率 >= 95%：
        - 记录当前阈值
        - k += k_step
        - 返回步骤 2
    5. 如果准确率在 [90%, 95%]：
        - 将第 k 个样本的相似度作为最优阈值
        - 结束优化
    6. 如果准确率 < 90%：
        - 使用上一次的阈值
        - 结束优化
```

## 项目结构

```
contrastive-text-classifier/
├── src/
│   ├── threshold/
│   │   ├── seed_optimizer.py      # 种子样本阈值优化器 ✨
│   │   ├── registry.py            # 阈值注册表 ✨
│   │   └── optimizer.py           # 传统阈值优化器
│   ├── retrieval/
│   │   ├── large_scale_index.py   # 大规模检索库管理器 ✨
│   │   └── faiss_index.py         # FAISS索引管理
│   └── ...
├── scripts/
│   ├── 05_seed_threshold_optimization.py  # 完整实验脚本 ✨
│   └── quick_test_seed_threshold.py        # 快速测试脚本 ✨
├── docs/
│   └── seed_threshold_optimization.md      # 详细技术文档 ✨
├── IMPLEMENTATION_SUMMARY.md               # 实现总结 ✨
└── SEED_THRESHOLD_README.md               # 本文件 ✨
```

## 快速开始

### 1. 快速测试（模拟数据）

```bash
cd contrastive-text-classifier
source .venv/bin/activate
python scripts/quick_test_seed_threshold.py
```

**输出示例**：
```
================================================================================
种子样本阈值优化快速测试
================================================================================

生成模拟检索库...
生成种子样本...
检索库: 1000 样本
种子样本: 50 样本

开始阈值优化...
Optimizing seed thresholds: 100%|██████████| 50/50

实验结果:
种子样本数: 50
标签数: 10
阈值: mean=0.9900, std=0.0000
准确率: mean=1.000, std=0.000

✅ 快速测试完成!
```

### 2. 完整实验（真实数据）

```bash
python scripts/05_seed_threshold_optimization.py \
    --model bge-small-zh \
    --corpus-size 50000 \
    --seed-size 1000 \
    --output experiments/seed_threshold
```

## 使用示例

### 基本使用

```python
from src.threshold import SeedThresholdOptimizer, SeedThresholdRegistry
from src.retrieval import LargeScaleIndexManager

# 1. 创建优化器
optimizer = SeedThresholdOptimizer(
    target_precision_high=0.95,  # 高准确率目标
    target_precision_low=0.90,  # 低准确率目标
    min_k=10,                   # 最小检索数
    max_k=1000,                 # 最大检索数
    k_step=10                   # k的增长步长
)

# 2. 创建检索函数
search_fn = index_manager.create_search_function(corpus_labels)

# 3. 优化所有种子样本
seed_thresholds = optimizer.optimize_all_seeds(
    seed_embeddings=seed_embeddings,
    seed_labels=seed_labels,
    index_search_fn=search_fn,
    corpus_labels=corpus_labels,
    show_progress=True
)

# 4. 注册阈值
registry = SeedThresholdRegistry()
for idx, result in seed_thresholds.items():
    registry.register(
        seed_index=idx,
        label=seed_labels[idx],
        threshold=result['threshold'],
        precision=result['precision'],
        recall_k=result['recall_k']
    )

# 5. 保存结果
registry.save("thresholds.json")

# 6. 查看统计信息
stats = registry.get_statistics()
print(f"平均阈值: {stats['threshold_mean']:.4f}")
print(f"平均准确率: {stats['precision_mean']:.3f}")
```

### 大规模索引

```python
from src.retrieval import LargeScaleIndexManager

# 创建大规模索引（支持百万级）
index_manager = LargeScaleIndexManager(
    dimension=768,
    index_type="IVFPQ",  # 内存效率最高
    n_list=4096,
    n_probe=128
)

# 构建索引
index_manager.build_index(corpus_embeddings, show_progress=True)

# 检索
distances, indices = index_manager.search(query_embeddings, top_k=100)
```

## 关键参数说明

### 种子样本阈值优化器

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `target_precision_high` | 0.95 | 继续扩大k的准确率阈值 |
| `target_precision_low` | 0.90 | 停止搜索的准确率阈值 |
| `min_k` | 10 | 最小检索数量 |
| `max_k` | 1000 | 最大检索数量 |
| `k_step` | 10 | k的增长步长 |
| `min_threshold` | 0.3 | 最小相似度阈值 |
| `max_threshold` | 0.99 | 最大相似度阈值 |

### 大规模索引管理器

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `dimension` | 768 | 向量维度 |
| `index_type` | "IVFPQ" | 索引类型 |
| `n_list` | 4096 | 倒排列表数 |
| `n_probe` | 128 | 搜索精度 |
| `m` | 64 | 子向量数（PQ） |
| `n_bits` | 8 | 量化精度 |

## 实验结果

### 输出文件

运行实验后会生成以下文件：

```
experiments/seed_threshold/
├── seed_thresholds.json       # 每条种子样本的阈值
├── experiment_report.json     # 实验报告和统计信息
└── validation_results.json    # 验证结果
```

### 结果示例

```json
{
  "statistics": {
    "total_seeds": 1000,
    "n_labels": 15,
    "threshold_mean": 0.7845,
    "threshold_std": 0.1234,
    "precision_mean": 0.91,
    "precision_std": 0.03
  }
}
```

## 技术要点符合性

您提出的三个核心要点均已实现：

✅ **要点1**：分类标签体系下，每个标签的文本库越丰富，识别多样性越高  
   - 支持百万至千万级大规模检索库  
   - 为每个标签选择多个种子样本  

✅ **要点2**：每条种子样本阈值单独设置，保证单样本准确率足够高  
   - `SeedThresholdOptimizer` 为每条种子独立优化阈值  
   - 准确率目标设置在 90%-95% 区间  

✅ **要点3**：阈值不能过高或过低，通过检索分析动态确定  
   - 自适应扩大k值直到准确率降至90%  
   - 使用第k个样本的相似度作为阈值  

## 文档

- **技术文档**：`docs/seed_threshold_optimization.md`
- **实现总结**：`IMPLEMENTATION_SUMMARY.md`
- **本文档**：`SEED_THRESHOLD_README.md`

## 后续改进

1. **并行优化**：使用多进程并行优化提升速度
2. **增量更新**：支持动态添加/删除种子样本
3. **自动参数**：基于验证集自动选择最优参数
4. **GPU优化**：充分利用GPU加速大规模索引

## 许可证

本项目为内部研究项目，仅供学习和研究使用。

## 联系方式

如有问题，请查看文档或联系项目维护者。
