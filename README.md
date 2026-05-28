# 对比文本安全分类器

基于对比文本表征的检索式分类系统，用于文本安全分类任务。

## 特性

- **零训练**: 基于检索的对比分类，无需模型训练
- **动态扩展**: 语料库可随时增量更新
- **可解释性**: 基于相似度匹配，结果可追溯
- **多标签**: 支持一条文本属于多个类别

## 技术栈

- Python 3.10+
- sentence-transformers: 对比模型
- FAISS: 向量检索
- scikit-learn: 评估指标

## 项目结构

```
contrastive-text-classifier/
├── config/           # 配置文件
├── data/             # 数据目录
├── src/              # 源代码
│   ├── data/         # 数据处理
│   ├── models/       # 模型封装
│   ├── retrieval/    # 向量检索
│   ├── threshold/    # 阈值优化
│   ├── classifier/   # 分类预测
│   └── evaluation/   # 评估模块
├── scripts/          # 执行脚本
└── tests/            # 测试代码
```

## 快速开始

```bash
# 安装依赖
uv sync

# 准备数据
python scripts/01_prepare_data.py

# 构建语料库
python scripts/02_build_corpus.py

# 评估模型
python scripts/04_evaluate.py
```

## 模型支持

- BGE-small-zh (512维)
- BGE-base-zh (768维)
- M3E-base (768维)
- GTE-base-zh (768维)
- Jina-v2-base-zh (768维)
