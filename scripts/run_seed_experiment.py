"""种子样本阈值优化完整实验

修复验证逻辑：使用种子样本独立索引进行预测，而非全量训练集索引。
同时对比统一阈值 vs 独立阈值的效果。
"""

from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
import json
import sys
import time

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


def select_seed_samples(train_df, seed_size, random_state=42):
    """从训练集中均匀选择种子样本"""
    n_labels = train_df['labels'].nunique()
    samples_per_label = max(1, seed_size // n_labels)
    
    seed_dfs = []
    for label in train_df['labels'].unique():
        label_df = train_df[train_df['labels'] == label]
        n_samples = min(samples_per_label, len(label_df))
        seed_dfs.append(label_df.sample(n=n_samples, random_state=random_state))
    
    seed_df = pd.concat(seed_dfs, ignore_index=True)
    
    if len(seed_df) < seed_size:
        remaining = seed_size - len(seed_df)
        remaining_df = train_df[~train_df.index.isin(seed_df.index)].sample(
            n=min(remaining, len(train_df) - len(seed_df)),
            random_state=random_state
        )
        seed_df = pd.concat([seed_df, remaining_df], ignore_index=True)
    
    return seed_df


def predict_with_seed_thresholds(
    test_embeddings, seed_index_manager, seed_labels, registry,
    default_threshold=0.5
):
    """使用种子样本独立阈值进行预测
    
    对每个测试样本：
    1. 在种子样本索引中检索最近邻
    2. 获取该种子样本的独立阈值
    3. 如果相似度 >= 阈值，预测为该种子样本的标签
    4. 否则，标记为未识别(-1)
    """
    predictions = []
    best_similarities = []
    best_thresholds = []
    
    for i in range(len(test_embeddings)):
        test_emb = test_embeddings[i].reshape(1, -1).astype('float32')
        dists, indices = seed_index_manager.search(test_emb, top_k=1, n_probe=50)
        
        top_dist = float(dists[0, 0])
        top_idx = int(indices[0, 0])
        top_label = int(seed_labels[top_idx])
        
        threshold = registry.get_threshold(top_idx)
        if threshold is None:
            threshold = default_threshold
        
        if top_dist >= threshold:
            predictions.append(top_label)
        else:
            predictions.append(-1)
        
        best_similarities.append(top_dist)
        best_thresholds.append(threshold)
    
    return np.array(predictions), np.array(best_similarities), np.array(best_thresholds)


def predict_with_unified_threshold(
    test_embeddings, seed_index_manager, seed_labels, unified_threshold
):
    """使用统一阈值进行预测"""
    predictions = []
    best_similarities = []
    
    for i in range(len(test_embeddings)):
        test_emb = test_embeddings[i].reshape(1, -1).astype('float32')
        dists, indices = seed_index_manager.search(test_emb, top_k=1, n_probe=50)
        
        top_dist = float(dists[0, 0])
        top_idx = int(indices[0, 0])
        top_label = int(seed_labels[top_idx])
        
        if top_dist >= unified_threshold:
            predictions.append(top_label)
        else:
            predictions.append(-1)
        
        best_similarities.append(top_dist)
    
    return np.array(predictions), np.array(best_similarities)


def evaluate_predictions(predictions, true_labels):
    """评估预测结果"""
    coverage = (predictions != -1).sum() / len(predictions)
    classified_mask = predictions != -1
    if classified_mask.sum() > 0:
        accuracy = (predictions[classified_mask] == true_labels[classified_mask]).sum() / classified_mask.sum()
    else:
        accuracy = 0.0
    
    # Per-label accuracy
    label_metrics = {}
    for label in np.unique(true_labels):
        label_mask = true_labels == label
        label_pred = predictions[label_mask]
        label_true = true_labels[label_mask]
        classified = label_pred != -1
        if classified.sum() > 0:
            label_acc = (label_pred[classified] == label_true[classified]).sum() / classified.sum()
        else:
            label_acc = 0.0
        label_coverage = classified.sum() / len(label_pred)
        label_metrics[int(label)] = {
            'accuracy': float(label_acc),
            'coverage': float(label_coverage),
            'n_total': int(len(label_pred)),
            'n_classified': int(classified.sum())
        }
    
    return {
        'coverage': float(coverage),
        'accuracy': float(accuracy),
        'n_total': int(len(predictions)),
        'n_classified': int(classified_mask.sum()),
        'per_label': label_metrics
    }


def run_experiment(
    model_name="bge-small-zh",
    seed_size=300,
    target_precision_high=0.95,
    target_precision_low=0.90,
    min_k=10,
    max_k=200,
    k_step=5,
    output_dir="experiments/seed_threshold_v2"
):
    """运行完整实验"""
    start_time = time.time()
    logger.info("=" * 80)
    logger.info("种子样本阈值优化实验 (v2 - 修复验证逻辑)")
    logger.info("=" * 80)
    
    # 1. 加载数据
    logger.info("\n[1/7] 加载数据...")
    config = load_config()
    raw_dir = config["paths"]["raw_dir"]
    raw_path = Path(raw_dir) / "tnews_raw.csv"
    
    if not raw_path.exists():
        download_tnews_dataset(output_dir=raw_dir)
    
    df = load_raw_dataset(raw_path)
    df = prepare_dataset(df, min_length=config["data"]["min_text_length"],
                         max_length=config["data"]["max_text_length"])
    
    train_df, val_df, test_df = split_dataset(
        df, test_ratio=config["data"]["test_ratio"],
        val_ratio=config["data"]["val_ratio"],
        random_seed=config["data"]["random_seed"]
    )
    
    logger.info(f"数据划分: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
    
    # 2. 加载模型
    logger.info(f"\n[2/7] 加载模型: {model_name}")
    model = ModelRegistry.create(model_name)
    dimension = model.get_model_info()["dimension"]
    
    # 3. 选择种子样本并编码
    logger.info(f"\n[3/7] 选择种子样本: {seed_size}")
    seed_df = select_seed_samples(train_df, seed_size)
    seed_texts = seed_df["text"].tolist()
    seed_labels = seed_df["labels"].values
    
    logger.info(f"编码种子样本 ({len(seed_texts)} 条)...")
    seed_embeddings = model.encode(seed_texts, batch_size=64, show_progress=True)
    
    # 4. 构建全量检索库（用于阈值优化）
    logger.info(f"\n[4/7] 构建全量检索库 ({len(train_df):,} 样本)...")
    corpus_texts = train_df["text"].tolist()
    corpus_labels = train_df["labels"].values
    
    logger.info(f"编码检索库...")
    corpus_embeddings = model.encode(corpus_texts, batch_size=64, show_progress=True)
    
    # 构建FAISS索引
    index_manager = FaissIndexManager(dimension=dimension)
    index_manager.build_index(corpus_embeddings)
    search_fn = lambda query, top_k: index_manager.search(query, top_k=top_k, n_probe=50)
    
    # 5. 种子样本阈值优化
    logger.info(f"\n[5/7] 种子样本阈值优化 (precision_target=[{target_precision_low}, {target_precision_high}])...")
    optimizer = SeedThresholdOptimizer(
        target_precision_high=target_precision_high,
        target_precision_low=target_precision_low,
        min_k=min_k, max_k=max_k, k_step=k_step
    )
    
    seed_thresholds = optimizer.optimize_all_seeds(
        seed_embeddings=seed_embeddings,
        seed_labels=seed_labels,
        index_search_fn=search_fn,
        corpus_labels=corpus_labels,
        show_progress=True
    )
    
    # 注册阈值
    registry = SeedThresholdRegistry()
    for idx, result in seed_thresholds.items():
        registry.register(
            seed_index=idx,
            label=int(seed_labels[idx]),
            threshold=result['threshold'],
            precision=result['precision'],
            recall_k=result['recall_k'],
            search_history=result.get('search_history', [])
        )
    
    stats = registry.get_statistics()
    logger.info(f"阈值统计: mean={stats['threshold_mean']:.4f}, std={stats['threshold_std']:.4f}")
    logger.info(f"准确率统计: mean={stats['precision_mean']:.3f}, std={stats['precision_std']:.3f}")
    
    # 6. 构建种子样本独立索引（用于预测）
    logger.info(f"\n[6/7] 构建种子样本索引并验证...")
    seed_index = FaissIndexManager(dimension=dimension)
    seed_index.build_index(seed_embeddings)
    
    # 编码测试集
    test_texts = test_df["text"].tolist()
    test_labels = test_df["labels"].values
    test_sample_size = min(2000, len(test_texts))
    
    logger.info(f"编码测试集 ({test_sample_size} 条)...")
    test_embeddings = model.encode(test_texts[:test_sample_size], batch_size=64, show_progress=True)
    test_labels_subset = test_labels[:test_sample_size]
    
    # 6a. 使用独立阈值预测
    logger.info("使用独立阈值预测...")
    pred_seed, sim_seed, thr_seed = predict_with_seed_thresholds(
        test_embeddings, seed_index, seed_labels, registry, default_threshold=0.5
    )
    seed_metrics = evaluate_predictions(pred_seed, test_labels_subset)
    
    # 6b. 使用统一阈值预测（搜索最优统一阈值）
    logger.info("搜索最优统一阈值...")
    best_unified = {'f1': 0, 'threshold': 0.5}
    for t in np.arange(0.5, 0.99, 0.01):
        pred_u, _ = predict_with_unified_threshold(
            test_embeddings, seed_index, seed_labels, t
        )
        m = evaluate_predictions(pred_u, test_labels_subset)
        # F1 = 2 * accuracy * coverage / (accuracy + coverage) if both > 0
        if m['accuracy'] > 0 and m['coverage'] > 0:
            f1 = 2 * m['accuracy'] * m['coverage'] / (m['accuracy'] + m['coverage'])
        else:
            f1 = 0
        if f1 > best_unified['f1']:
            best_unified = {'f1': f1, 'threshold': float(t), 'metrics': m}
    
    unified_threshold = best_unified['threshold']
    logger.info(f"最优统一阈值: {unified_threshold:.2f} (F1={best_unified['f1']:.4f})")
    
    pred_unified, sim_unified = predict_with_unified_threshold(
        test_embeddings, seed_index, seed_labels, unified_threshold
    )
    unified_metrics = evaluate_predictions(pred_unified, test_labels_subset)
    
    # 7. 保存结果
    logger.info(f"\n[7/7] 保存结果...")
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    registry.save(output_path / "seed_thresholds.json")
    
    # 计算综合指标
    def compute_f1(metrics):
        a, c = metrics['accuracy'], metrics['coverage']
        return 2 * a * c / (a + c) if (a + c) > 0 else 0
    
    seed_f1 = compute_f1(seed_metrics)
    unified_f1 = compute_f1(unified_metrics)
    
    comparison = {
        'experiment_config': {
            'model': model_name,
            'seed_size': int(len(seed_texts)),
            'corpus_size': int(len(corpus_texts)),
            'test_size': int(test_sample_size),
            'target_precision_high': target_precision_high,
            'target_precision_low': target_precision_low,
            'min_k': min_k, 'max_k': max_k, 'k_step': k_step
        },
        'seed_threshold_stats': {
            'threshold_mean': stats['threshold_mean'],
            'threshold_std': stats['threshold_std'],
            'precision_mean': stats['precision_mean'],
            'precision_std': stats['precision_std']
        },
        'independent_threshold': {
            'coverage': seed_metrics['coverage'],
            'accuracy': seed_metrics['accuracy'],
            'f1': seed_f1,
            'n_classified': seed_metrics['n_classified']
        },
        'unified_threshold': {
            'threshold': unified_threshold,
            'coverage': unified_metrics['coverage'],
            'accuracy': unified_metrics['accuracy'],
            'f1': unified_f1,
            'n_classified': unified_metrics['n_classified']
        },
        'improvement': {
            'coverage_diff': seed_metrics['coverage'] - unified_metrics['coverage'],
            'accuracy_diff': seed_metrics['accuracy'] - unified_metrics['accuracy'],
            'f1_diff': seed_f1 - unified_f1
        },
        'elapsed_seconds': time.time() - start_time
    }
    
    with open(output_path / "comparison_report.json", 'w', encoding='utf-8') as f:
        json.dump(comparison, f, indent=2, ensure_ascii=False)
    
    # 打印对比结果
    logger.success("\n" + "=" * 60)
    logger.success("实验结果对比")
    logger.success("=" * 60)
    logger.success(f"{'指标':<15} {'独立阈值':>10} {'统一阈值':>10} {'提升':>10}")
    logger.success("-" * 50)
    logger.success(f"{'覆盖率':<15} {seed_metrics['coverage']:>10.4f} {unified_metrics['coverage']:>10.4f} {comparison['improvement']['coverage_diff']:>+10.4f}")
    logger.success(f"{'准确率':<15} {seed_metrics['accuracy']:>10.4f} {unified_metrics['accuracy']:>10.4f} {comparison['improvement']['accuracy_diff']:>+10.4f}")
    logger.success(f"{'F1':<15} {seed_f1:>10.4f} {unified_f1:>10.4f} {comparison['improvement']['f1_diff']:>+10.4f}")
    logger.success(f"{'分类样本数':<15} {seed_metrics['n_classified']:>10d} {unified_metrics['n_classified']:>10d}")
    logger.success(f"\n独立阈值统计: mean={stats['threshold_mean']:.4f}, std={stats['threshold_std']:.4f}")
    logger.success(f"统一阈值: {unified_threshold:.2f}")
    logger.success(f"\n结果保存在: {output_path}")
    
    return comparison


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="bge-small-zh")
    parser.add_argument("--seed-size", type=int, default=300)
    parser.add_argument("--precision-high", type=float, default=0.95)
    parser.add_argument("--precision-low", type=float, default=0.90)
    parser.add_argument("--min-k", type=int, default=10)
    parser.add_argument("--max-k", type=int, default=200)
    parser.add_argument("--k-step", type=int, default=5)
    parser.add_argument("--output", default="experiments/seed_threshold_v2")
    args = parser.parse_args()
    
    run_experiment(
        model_name=args.model,
        seed_size=args.seed_size,
        target_precision_high=args.precision_high,
        target_precision_low=args.precision_low,
        min_k=args.min_k, max_k=args.max_k, k_step=args.k_step,
        output_dir=args.output
    )
