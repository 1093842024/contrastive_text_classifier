"""V3实验：增加种子数 + 多种子投票机制"""

from pathlib import Path
import numpy as np
import pandas as pd
import json
import sys
import time
from collections import Counter

sys.path.insert(0, str(Path(__file__).parent.parent))

from loguru import logger
from tqdm import tqdm

from src.utils.config import load_config
from src.models.embeddings import ModelRegistry
from src.data.dataset import download_tnews_dataset, load_raw_dataset, prepare_dataset
from src.data.preprocessing import split_dataset
from src.retrieval.faiss_index import FaissIndexManager
from src.threshold.seed_optimizer_v2 import SeedThresholdOptimizerV2
from src.threshold.registry import SeedThresholdRegistry


def select_seed_samples(train_df, seed_size, random_state=42):
    n_labels = train_df['labels'].nunique()
    samples_per_label = max(1, seed_size // n_labels)
    seed_dfs = []
    for label in train_df['labels'].unique():
        label_df = train_df[train_df['labels'] == label]
        seed_dfs.append(label_df.sample(n=min(samples_per_label, len(label_df)), random_state=random_state))
    seed_df = pd.concat(seed_dfs, ignore_index=True)
    if len(seed_df) < seed_size:
        remaining = seed_size - len(seed_df)
        remaining_df = train_df[~train_df.index.isin(seed_df.index)].sample(
            n=min(remaining, len(train_df) - len(seed_df)), random_state=random_state)
        seed_df = pd.concat([seed_df, remaining_df], ignore_index=True)
    return seed_df


def predict_multi_seed_voting(
    test_embeddings, seed_index, seed_labels, registry,
    top_k_seeds=5, default_threshold=0.5
):
    """多种子投票预测
    
    对每个测试样本：
    1. 检索 top-k 个最近种子样本
    2. 对每个种子，检查相似度是否超过其阈值
    3. 通过的种子参与投票（权重=相似度）
    4. 得票最多的标签为预测结果
    5. 无种子通过则标记为未识别
    """
    predictions = []
    confidences = []
    
    for i in range(len(test_embeddings)):
        test_emb = test_embeddings[i].reshape(1, -1).astype('float32')
        dists, indices = seed_index.search(test_emb, top_k=top_k_seeds, n_probe=50)
        
        votes = Counter()
        total_weight = 0
        
        for j in range(top_k_seeds):
            sim = float(dists[0, j])
            seed_idx = int(indices[0, j])
            threshold = registry.get_threshold(seed_idx) or default_threshold
            
            if sim >= threshold:
                label = int(seed_labels[seed_idx])
                votes[label] += sim  # 加权投票
                total_weight += sim
        
        if votes:
            best_label = votes.most_common(1)[0][0]
            confidence = total_weight / top_k_seeds
            predictions.append(best_label)
            confidences.append(confidence)
        else:
            predictions.append(-1)
            confidences.append(0.0)
    
    return np.array(predictions), np.array(confidences)


def predict_single_seed(test_embeddings, seed_index, seed_labels, registry, default_threshold=0.5):
    """单种子预测（最近邻）"""
    predictions = []
    for i in range(len(test_embeddings)):
        test_emb = test_embeddings[i].reshape(1, -1).astype('float32')
        dists, indices = seed_index.search(test_emb, top_k=1, n_probe=50)
        top_dist, top_idx = float(dists[0, 0]), int(indices[0, 0])
        threshold = registry.get_threshold(top_idx) or default_threshold
        predictions.append(int(seed_labels[top_idx]) if top_dist >= threshold else -1)
    return np.array(predictions)


def predict_unified(test_embeddings, seed_index, seed_labels, threshold):
    """统一阈值预测"""
    predictions = []
    for i in range(len(test_embeddings)):
        test_emb = test_embeddings[i].reshape(1, -1).astype('float32')
        dists, indices = seed_index.search(test_emb, top_k=1, n_probe=50)
        top_dist, top_idx = float(dists[0, 0]), int(indices[0, 0])
        predictions.append(int(seed_labels[top_idx]) if top_dist >= threshold else -1)
    return np.array(predictions)


def evaluate(predictions, true_labels):
    coverage = (predictions != -1).sum() / len(predictions)
    classified = predictions != -1
    accuracy = (predictions[classified] == true_labels[classified]).sum() / max(classified.sum(), 1)
    f1 = 2 * accuracy * coverage / (accuracy + coverage) if (accuracy + coverage) > 0 else 0
    return {'coverage': float(coverage), 'accuracy': float(accuracy), 'f1': float(f1),
            'n_classified': int(classified.sum()), 'n_total': int(len(predictions))}


def run_v3():
    logger.info("=" * 80)
    logger.info("V3实验：增加种子数 + 多种子投票")
    logger.info("=" * 80)
    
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
    
    model = ModelRegistry.create("bge-small-zh")
    dimension = model.get_model_info()["dimension"]
    
    # 编码全量检索库
    corpus_texts = train_df["text"].tolist()
    corpus_labels = train_df["labels"].values
    logger.info(f"编码检索库 ({len(corpus_texts):,} 条)...")
    corpus_embeddings = model.encode(corpus_texts, batch_size=64, show_progress=True)
    
    # 测试集
    test_texts = test_df["text"].tolist()
    test_labels_arr = test_df["labels"].values
    test_sample_size = min(2000, len(test_texts))
    logger.info(f"编码测试集 ({test_sample_size} 条)...")
    test_embeddings = model.encode(test_texts[:test_sample_size], batch_size=64, show_progress=True)
    test_labels_subset = test_labels_arr[:test_sample_size]
    
    # 实验配置：不同种子数 × 不同target_precision
    configs = [
        {"seed_size": 500, "target_precision": 0.60, "search_k": 300},
        {"seed_size": 500, "target_precision": 0.50, "search_k": 300},
        {"seed_size": 500, "target_precision": 0.40, "search_k": 300},
        {"seed_size": 1000, "target_precision": 0.60, "search_k": 300},
        {"seed_size": 1000, "target_precision": 0.50, "search_k": 300},
        {"seed_size": 1000, "target_precision": 0.40, "search_k": 300},
        {"seed_size": 2000, "target_precision": 0.50, "search_k": 300},
        {"seed_size": 2000, "target_precision": 0.40, "search_k": 300},
    ]
    
    results = []
    
    for i, cfg in enumerate(configs):
        logger.info(f"\n{'='*60}")
        logger.info(f"配置 {i+1}/{len(configs)}: seed_size={cfg['seed_size']}, target_prec={cfg['target_precision']}, search_k={cfg['search_k']}")
        
        # 选择种子
        seed_df = select_seed_samples(train_df, cfg['seed_size'])
        seed_texts = seed_df["text"].tolist()
        seed_labels = seed_df["labels"].values
        logger.info(f"编码种子样本 ({len(seed_texts)} 条)...")
        seed_embeddings = model.encode(seed_texts, batch_size=64, show_progress=True)
        
        # 构建索引
        corpus_index = FaissIndexManager(dimension=dimension)
        corpus_index.build_index(corpus_embeddings)
        search_fn = lambda query, top_k: corpus_index.search(query, top_k=top_k, n_probe=50)
        
        seed_index = FaissIndexManager(dimension=dimension)
        seed_index.build_index(seed_embeddings)
        
        # 优化阈值
        optimizer = SeedThresholdOptimizerV2(
            target_precision=cfg['target_precision'],
            search_k=cfg['search_k'],
            min_correct=3,
            fallback_strategy="percentile"
        )
        
        seed_thresholds = optimizer.optimize_all_seeds(
            seed_embeddings=seed_embeddings, seed_labels=seed_labels,
            index_search_fn=search_fn, corpus_labels=corpus_labels,
            show_progress=True
        )
        
        registry = SeedThresholdRegistry()
        for idx, result in seed_thresholds.items():
            registry.register(seed_index=idx, label=int(seed_labels[idx]),
                            threshold=result['threshold'], precision=result['precision'],
                            recall_k=result.get('recall_k', 0),
                            search_history=result.get('search_history', []))
        
        stats = registry.get_statistics()
        
        # 1) 单种子独立阈值
        pred_single = predict_single_seed(test_embeddings, seed_index, seed_labels, registry)
        single_metrics = evaluate(pred_single, test_labels_subset)
        
        # 2) 多种子投票 (k=5)
        pred_vote5, _ = predict_multi_seed_voting(
            test_embeddings, seed_index, seed_labels, registry, top_k_seeds=5)
        vote5_metrics = evaluate(pred_vote5, test_labels_subset)
        
        # 3) 多种子投票 (k=10)
        pred_vote10, _ = predict_multi_seed_voting(
            test_embeddings, seed_index, seed_labels, registry, top_k_seeds=10)
        vote10_metrics = evaluate(pred_vote10, test_labels_subset)
        
        # 4) 最优统一阈值
        best_uf1, best_ut, best_um = 0, 0.5, {}
        for t in np.arange(0.3, 0.99, 0.01):
            pred_u = predict_unified(test_embeddings, seed_index, seed_labels, t)
            m = evaluate(pred_u, test_labels_subset)
            if m['f1'] > best_uf1:
                best_uf1, best_ut, best_um = m['f1'], float(t), m
        
        result = {
            'config': cfg,
            'threshold_stats': {'mean': stats['threshold_mean'], 'std': stats['threshold_std']},
            'single_seed': single_metrics,
            'vote_k5': vote5_metrics,
            'vote_k10': vote10_metrics,
            'unified': {**best_um, 'threshold': best_ut}
        }
        results.append(result)
        
        logger.info(f"单种子: cov={single_metrics['coverage']:.4f}, acc={single_metrics['accuracy']:.4f}, F1={single_metrics['f1']:.4f}")
        logger.info(f"投票k=5: cov={vote5_metrics['coverage']:.4f}, acc={vote5_metrics['accuracy']:.4f}, F1={vote5_metrics['f1']:.4f}")
        logger.info(f"投票k=10: cov={vote10_metrics['coverage']:.4f}, acc={vote10_metrics['accuracy']:.4f}, F1={vote10_metrics['f1']:.4f}")
        logger.info(f"统一: thr={best_ut:.2f}, F1={best_um['f1']:.4f}")
    
    # 保存
    output_path = Path("experiments/v3_results")
    output_path.mkdir(parents=True, exist_ok=True)
    with open(output_path / "results.json", 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    # 汇总
    logger.success("\n" + "=" * 130)
    logger.success("V3实验结果汇总")
    logger.success("=" * 130)
    logger.success(f"{'#':<3} {'seeds':>6} {'tgt_p':>5} {'阈值μ':>7} {'单cov':>6} {'单acc':>6} {'单F1':>6} {'v5cov':>6} {'v5acc':>6} {'v5F1':>6} {'v10F1':>7} {'统F1':>6}")
    logger.success("-" * 130)
    for i, r in enumerate(results):
        c = r['config']
        ts = r['threshold_stats']
        s = r['single_seed']
        v5 = r['vote_k5']
        v10 = r['vote_k10']
        u = r['unified']
        logger.success(f"{i+1:<3} {c['seed_size']:>6d} {c['target_precision']:>5.2f} {ts['mean']:>7.4f} {s['coverage']:>6.4f} {s['accuracy']:>6.4f} {s['f1']:>6.4f} {v5['coverage']:>6.4f} {v5['accuracy']:>6.4f} {v5['f1']:>6.4f} {v10['f1']:>7.4f} {u['f1']:>6.4f}")
    
    logger.success(f"\n结果保存在: {output_path}")
    return results


if __name__ == "__main__":
    run_v3()
