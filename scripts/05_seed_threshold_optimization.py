"""种子样本阈值优化实验

按照用户提供的方案为每条种子样本优化阈值：
1. 搭建大规模文本检索库（使用训练集全部样本作为检索库）
2. 对每条种子样本做 top-k 召回
3. 分析召回样本的准确率，当准确率 ≥ 95% 时扩大 k
4. 直到准确率降至 ~90% 时，将第 k 个样本的相似度作为阈值
"""

from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
import json
import sys

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from loguru import logger
from tqdm import tqdm

from src.utils.config import load_config
from src.models.embeddings import ModelRegistry
from src.data.dataset import download_tnews_dataset, load_raw_dataset, prepare_dataset
from src.data.preprocessing import split_dataset
from src.retrieval.faiss_index import FaissIndexManager
from src.threshold.seed_optimizer import SeedThresholdOptimizer
from src.threshold.registry import SeedThresholdRegistry
from src.evaluation.metrics import ModelEvaluator


def run_seed_threshold_experiment(
    model_name: str = "bge-small-zh",
    seed_size: int = 1000,
    use_full_corpus: bool = True,
    corpus_size: Optional[int] = None,
    target_precision_high: float = 0.95,
    target_precision_low: float = 0.90,
    output_dir: str = "experiments/seed_threshold"
):
    """运行种子样本阈值优化实验
    
    Args:
        model_name: 模型名称
        seed_size: 种子样本数
        use_full_corpus: 是否使用全部数据作为检索库（默认True）
        corpus_size: 检索库大小（仅当use_full_corpus=False时有效）
        target_precision_high: 高准确率目标
        target_precision_low: 低准确率目标
        output_dir: 输出目录
    """
    logger.info("=" * 80)
    logger.info("种子样本阈值优化实验")
    logger.info("=" * 80)
    
    # 1. 加载数据
    logger.info("\n[1/6] 加载数据...")
    config = load_config()
    raw_dir = config["paths"]["raw_dir"]
    raw_path = Path(raw_dir) / "tnews_raw.csv"
    
    if not raw_path.exists():
        logger.info("下载数据集...")
        download_tnews_dataset(output_dir=raw_dir)
    
    df = load_raw_dataset(raw_path)
    df = prepare_dataset(
        df,
        min_length=config["data"]["min_text_length"],
        max_length=config["data"]["max_text_length"]
    )
    
    train_df, val_df, test_df = split_dataset(
        df,
        test_ratio=config["data"]["test_ratio"],
        val_ratio=config["data"]["val_ratio"],
        random_seed=config["data"]["random_seed"]
    )
    
    logger.info(f"数据划分: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
    
    # 2. 加载模型并编码
    logger.info(f"\n[2/6] 加载模型: {model_name}")
    model = ModelRegistry.create(model_name)
    dimension = model.get_model_info()["dimension"]
    
    # 构建检索库
    if use_full_corpus:
        # 使用训练集的全部数据作为检索库
        logger.info(f"\n构建检索库: 使用全部训练集数据 ({len(train_df):,} 样本)")
        corpus_df = train_df
    else:
        # 使用指定数量的样本
        actual_corpus_size = corpus_size or len(train_df)
        logger.info(f"\n构建检索库: {actual_corpus_size:,} 样本")
        corpus_df = train_df.sample(n=min(actual_corpus_size, len(train_df)), random_state=42)
    
    corpus_texts = corpus_df["text"].tolist()
    corpus_labels = corpus_df["labels"].values
    
    logger.info(f"编码检索库文本 ({len(corpus_texts):,} 条)...")
    corpus_embeddings = model.encode(corpus_texts, batch_size=64, show_progress=True)
    
    # 选择种子样本（每个类别抽样若干样本）
    logger.info(f"\n选择种子样本: {seed_size:,} 样本")
    
    # 计算每个类别应该选择的样本数
    n_labels = train_df['labels'].nunique()
    samples_per_label = max(1, seed_size // n_labels)
    
    seed_dfs = []
    for label in train_df['labels'].unique():
        label_df = train_df[train_df['labels'] == label]
        n_samples = min(samples_per_label, len(label_df))
        seed_dfs.append(label_df.sample(n=n_samples, random_state=42))
    
    seed_df = pd.concat(seed_dfs, ignore_index=True)
    
    # 如果样本不够，随机补充
    if len(seed_df) < seed_size:
        remaining = seed_size - len(seed_df)
        remaining_df = train_df[~train_df.index.isin(seed_df.index)].sample(
            n=min(remaining, len(train_df) - len(seed_df)), 
            random_state=42
        )
        seed_df = pd.concat([seed_df, remaining_df], ignore_index=True)
    
    # 确保种子样本不在检索库中（避免自匹配）
    # 实际上，种子样本应该是检索库的一个子集，用于优化阈值
    # 但为了验证效果，我们可以从检索库中排除种子样本
    # 这里我们保留种子样本在检索库中，因为这是实际应用场景
    
    seed_texts = seed_df["text"].tolist()
    seed_labels = seed_df["labels"].values
    
    logger.info(f"编码种子样本 ({len(seed_texts):,} 条)...")
    seed_embeddings = model.encode(seed_texts, batch_size=64, show_progress=True)
    
    # 3. 构建检索索引
    logger.info(f"\n[3/6] 构建检索索引...")
    
    # 根据检索库大小选择索引类型
    if len(corpus_embeddings) > 100000:
        # 大规模库，使用IVF索引
        from src.retrieval.large_scale_index import LargeScaleIndexManager
        index_manager = LargeScaleIndexManager(
            dimension=dimension,
            index_type="IVFFlat",
            n_list=min(4096, len(corpus_embeddings) // 39),
            n_probe=128
        )
    else:
        # 中小规模库，使用普通索引
        index_manager = FaissIndexManager(
            dimension=dimension,
            index_type="IVFFlat",
            n_list=100
        )
    
    index_manager.build_index(corpus_embeddings)
    
    # 4. 优化每条种子样本的阈值
    logger.info(f"\n[4/6] 优化种子样本阈值...")
    optimizer = SeedThresholdOptimizer(
        target_precision_high=target_precision_high,
        target_precision_low=target_precision_low,
        min_k=10,
        max_k=500,
        k_step=10,
        min_threshold=0.3,
        max_threshold=0.99
    )
    
    # 创建检索函数
    def search_fn(query_embedding, top_k):
        if hasattr(index_manager, 'n_probe'):
            return index_manager.search(query_embedding, top_k=top_k)
        else:
            return index_manager.search(query_embedding, top_k=top_k, n_probe=20)
    
    # 批量优化
    seed_thresholds = optimizer.optimize_all_seeds(
        seed_embeddings=seed_embeddings,
        seed_labels=seed_labels,
        index_search_fn=search_fn,
        corpus_labels=corpus_labels,
        show_progress=True
    )
    
    # 5. 注册阈值并保存
    logger.info(f"\n[5/6] 注册阈值并保存...")
    registry = SeedThresholdRegistry()
    
    for idx, result in seed_thresholds.items():
        registry.register(
            seed_index=idx,
            label=seed_labels[idx],
            threshold=result['threshold'],
            precision=result['precision'],
            recall_k=result['recall_k'],
            search_history=result.get('search_history', [])
        )
    
    # 保存结果
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    registry.save(output_path / "seed_thresholds.json")
    
    # 打印统计信息
    logger.info(f"\n阈值注册表统计:")
    stats = registry.get_statistics()
    logger.info(f"  种子样本数: {stats['total_seeds']}")
    logger.info(f"  标签数: {stats['n_labels']}")
    logger.info(f"  阈值: mean={stats['threshold_mean']:.4f}, std={stats['threshold_std']:.4f}")
    logger.info(f"  准确率: mean={stats['precision_mean']:.3f}, std={stats['precision_std']:.3f}")
    
    # 保存详细报告
    report = {
        'experiment_config': {
            'model': model_name,
            'corpus_size': len(corpus_texts),
            'seed_size': len(seed_texts),
            'use_full_corpus': use_full_corpus,
            'target_precision_high': target_precision_high,
            'target_precision_low': target_precision_low
        },
        'statistics': stats,
        'per_label_stats': stats['labels']
    }
    
    with open(output_path / "experiment_report.json", 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    # 6. 验证阈值效果
    logger.info(f"\n[6/6] 验证阈值效果...")
    
    # 使用测试集验证
    test_texts = test_df["text"].tolist()
    test_labels = test_df["labels"].values
    
    # 限制测试样本数量以提高速度
    test_sample_size = min(1000, len(test_texts))
    logger.info(f"编码测试集 ({test_sample_size} 条)...")
    test_embeddings = model.encode(test_texts[:test_sample_size], batch_size=64, show_progress=True)
    test_labels_subset = test_labels[:test_sample_size]
    
    # 用种子样本进行检索预测
    logger.info(f"预测测试集...")
    predictions = []
    similarities = []
    
    for i, test_emb in enumerate(tqdm(test_embeddings, desc="预测中")):
        test_emb = test_emb.reshape(1, -1).astype('float32')
        
        if hasattr(index_manager, 'n_probe'):
            dists, indices = index_manager.search(test_emb, top_k=10)
        else:
            dists, indices = index_manager.search(test_emb, top_k=10, n_probe=20)
        
        # 获取最近的种子样本
        top_dist = dists[0, 0]
        top_idx = indices[0, 0]
        top_label = corpus_labels[top_idx]
        
        # 获取该种子样本的阈值
        threshold = registry.get_threshold(top_idx)
        if threshold is None:
            threshold = 0.5  # 默认阈值
        
        # 根据阈值判断
        if top_dist >= threshold:
            predictions.append(top_label)
        else:
            predictions.append(-1)  # 未识别
        
        similarities.append(top_dist)
    
    # 评估
    predictions = np.array(predictions)
    test_labels_subset = np.array(test_labels_subset)
    
    # 计算覆盖率和准确率
    coverage = (predictions != -1).sum() / len(predictions)
    correct_mask = predictions == test_labels_subset
    accuracy = correct_mask[predictions != -1].sum() / max((predictions != -1).sum(), 1)
    
    logger.success(f"\n验证结果:")
    logger.success(f"  覆盖率: {coverage:.4f}")
    logger.success(f"  准确率: {accuracy:.4f}")
    
    # 保存验证结果
    validation_results = {
        'coverage': float(coverage),
        'accuracy': float(accuracy),
        'n_test_samples': len(test_labels_subset),
        'n_corpus_samples': len(corpus_texts)
    }
    
    with open(output_path / "validation_results.json", 'w', encoding='utf-8') as f:
        json.dump(validation_results, f, indent=2, ensure_ascii=False)
    
    logger.success(f"\n实验完成! 结果保存在: {output_path}")
    
    return registry, stats


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="种子样本阈值优化实验")
    parser.add_argument("--model", type=str, default="bge-small-zh", help="模型名称")
    parser.add_argument("--seed-size", type=int, default=1000, help="种子样本数")
    parser.add_argument("--use-full-corpus", action="store_true", default=True, 
                       help="使用全部训练集作为检索库（默认True）")
    parser.add_argument("--corpus-size", type=int, default=None, 
                       help="检索库大小（仅当--no-full-corpus时有效）")
    parser.add_argument("--output", type=str, default="experiments/seed_threshold", help="输出目录")
    args = parser.parse_args()
    
    run_seed_threshold_experiment(
        model_name=args.model,
        seed_size=args.seed_size,
        use_full_corpus=args.use_full_corpus,
        corpus_size=args.corpus_size,
        output_dir=args.output
    )
