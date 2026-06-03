"""参数扫描实验：不同precision目标下的种子阈值优化效果对比"""

from pathlib import Path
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
            n=min(remaining, len(train_df) - len(seed_df)), random_state=random_state)
        seed_df = pd.concat([seed_df, remaining_df], ignore_index=True)
    return seed_df


def predict_with_seed_thresholds(test_embeddings, seed_index, seed_labels, registry, default_threshold=0.5):
    predictions = []
    for i in range(len(test_embeddings)):
        test_emb = test_embeddings[i].reshape(1, -1).astype('float32')
        dists, indices = seed_index.search(test_emb, top_k=1, n_probe=50)
        top_dist = float(dists[0, 0])
        top_idx = int(indices[0, 0])
        top_label = int(seed_labels[top_idx])
        threshold = registry.get_threshold(top_idx)
        if threshold is None:
            threshold = default_threshold
        predictions.append(top_label if top_dist >= threshold else -1)
    return np.array(predictions)


def predict_with_unified_threshold(test_embeddings, seed_index, seed_labels, threshold):
    predictions = []
    for i in range(len(test_embeddings)):
        test_emb = test_embeddings[i].reshape(1, -1).astype('float32')
        dists, indices = seed_index.search(test_emb, top_k=1, n_probe=50)
        top_dist = float(dists[0, 0])
        top_idx = int(indices[0, 0])
        top_label = int(seed_labels[top_idx])
        predictions.append(top_label if top_dist >= threshold else -1)
    return np.array(predictions)


def evaluate(predictions, true_labels):
    coverage = (predictions != -1).sum() / len(predictions)
    classified = predictions != -1
    if classified.sum() > 0:
        accuracy = (predictions[classified] == true_labels[classified]).sum() / classified.sum()
    else:
        accuracy = 0.0
    f1 = 2 * accuracy * coverage / (accuracy + coverage) if (accuracy + coverage) > 0 else 0
    return {'coverage': float(coverage), 'accuracy': float(accuracy), 'f1': float(f1),
            'n_classified': int(classified.sum())}


def run_sweep():
    logger.info("=" * 80)
    logger.info("参数扫描实验")
    logger.info("=" * 80)
    
    # 加载数据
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
        random_seed=config["data"]["random_seed"])
    
    # 加载模型
    model = ModelRegistry.create("bge-small-zh")
    dimension = model.get_model_info()["dimension"]
    
    # 选择种子样本并编码
    seed_size = 300
    seed_df = select_seed_samples(train_df, seed_size)
    seed_texts = seed_df["text"].tolist()
    seed_labels = seed_df["labels"].values
    seed_embeddings = model.encode(seed_texts, batch_size=64, show_progress=True)
    
    # 构建全量检索库
    corpus_texts = train_df["text"].tolist()
    corpus_labels = train_df["labels"].values
    corpus_embeddings = model.encode(corpus_texts, batch_size=64, show_progress=True)
    
    # 构建种子索引
    seed_index = FaissIndexManager(dimension=dimension)
    seed_index.build_index(seed_embeddings)
    
    # 编码测试集
    test_texts = test_df["text"].tolist()
    test_labels_arr = test_df["labels"].values
    test_sample_size = min(2000, len(test_texts))
    test_embeddings = model.encode(test_texts[:test_sample_size], batch_size=64, show_progress=True)
    test_labels_subset = test_labels_arr[:test_sample_size]
    
    # 参数扫描配置
    param_configs = [
        {"precision_high": 0.95, "precision_low": 0.90, "min_k": 10, "max_k": 200, "k_step": 5},
        {"precision_high": 0.85, "precision_low": 0.80, "min_k": 10, "max_k": 200, "k_step": 5},
        {"precision_high": 0.75, "precision_low": 0.70, "min_k": 10, "max_k": 200, "k_step": 5},
        {"precision_high": 0.65, "precision_low": 0.60, "min_k": 10, "max_k": 200, "k_step": 5},
        {"precision_high": 0.55, "precision_low": 0.50, "min_k": 10, "max_k": 200, "k_step": 5},
        {"precision_high": 0.80, "precision_low": 0.70, "min_k": 10, "max_k": 500, "k_step": 10},
        {"precision_high": 0.70, "precision_low": 0.60, "min_k": 20, "max_k": 500, "k_step": 10},
    ]
    
    results = []
    
    for i, params in enumerate(param_configs):
        logger.info(f"\n--- 配置 {i+1}/{len(param_configs)}: {params} ---")
        
        # 构建检索索引
        corpus_index = FaissIndexManager(dimension=dimension)
        corpus_index.build_index(corpus_embeddings)
        search_fn = lambda query, top_k, ci=corpus_index: ci.search(query, top_k=top_k, n_probe=50)
        
        # 优化阈值
        optimizer = SeedThresholdOptimizer(
            target_precision_high=params["precision_high"],
            target_precision_low=params["precision_low"],
            min_k=params["min_k"], max_k=params["max_k"], k_step=params["k_step"]
        )
        
        seed_thresholds = optimizer.optimize_all_seeds(
            seed_embeddings=seed_embeddings, seed_labels=seed_labels,
            index_search_fn=search_fn, corpus_labels=corpus_labels,
            show_progress=True
        )
        
        # 注册阈值
        registry = SeedThresholdRegistry()
        for idx, result in seed_thresholds.items():
            registry.register(seed_index=idx, label=int(seed_labels[idx]),
                            threshold=result['threshold'], precision=result['precision'],
                            recall_k=result['recall_k'], search_history=result.get('search_history', []))
        
        stats = registry.get_statistics()
        
        # 评估独立阈值
        pred_seed = predict_with_seed_thresholds(test_embeddings, seed_index, seed_labels, registry)
        seed_metrics = evaluate(pred_seed, test_labels_subset)
        
        # 搜索最优统一阈值
        best_unified_f1 = 0
        best_unified_metrics = {}
        best_unified_threshold = 0.5
        for t in np.arange(0.3, 0.99, 0.01):
            pred_u = predict_with_unified_threshold(test_embeddings, seed_index, seed_labels, t)
            m = evaluate(pred_u, test_labels_subset)
            if m['f1'] > best_unified_f1:
                best_unified_f1 = m['f1']
                best_unified_metrics = m
                best_unified_threshold = float(t)
        
        result = {
            'params': params,
            'seed_threshold_stats': {
                'mean': stats['threshold_mean'],
                'std': stats['threshold_std'],
                'precision_mean': stats['precision_mean']
            },
            'independent_threshold': seed_metrics,
            'unified_threshold': {**best_unified_metrics, 'threshold': best_unified_threshold}
        }
        results.append(result)
        
        logger.info(f"独立阈值: coverage={seed_metrics['coverage']:.4f}, accuracy={seed_metrics['accuracy']:.4f}, F1={seed_metrics['f1']:.4f}")
        logger.info(f"统一阈值: threshold={best_unified_threshold:.2f}, coverage={best_unified_metrics['coverage']:.4f}, accuracy={best_unified_metrics['accuracy']:.4f}, F1={best_unified_metrics['f1']:.4f}")
    
    # 保存结果
    output_path = Path("experiments/param_sweep")
    output_path.mkdir(parents=True, exist_ok=True)
    with open(output_path / "sweep_results.json", 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    # 打印汇总表
    logger.success("\n" + "=" * 100)
    logger.success("参数扫描结果汇总")
    logger.success("=" * 100)
    logger.success(f"{'#':<3} {'precision目标':<16} {'独立cov':>8} {'独立acc':>8} {'独立F1':>8} {'统一thr':>8} {'统一cov':>8} {'统一acc':>8} {'统一F1':>8}")
    logger.success("-" * 100)
    for i, r in enumerate(results):
        p = r['params']
        prec_str = f"[{p['precision_low']:.2f},{p['precision_high']:.2f}]"
        si = r['independent_threshold']
        su = r['unified_threshold']
        logger.success(f"{i+1:<3} {prec_str:<16} {si['coverage']:>8.4f} {si['accuracy']:>8.4f} {si['f1']:>8.4f} {su['threshold']:>8.2f} {su['coverage']:>8.4f} {su['accuracy']:>8.4f} {su['f1']:>8.4f}")
    
    logger.success(f"\n结果保存在: {output_path}")
    return results


if __name__ == "__main__":
    run_sweep()
