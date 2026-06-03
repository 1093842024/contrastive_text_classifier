"""V2实验：使用改进的precision-scan阈值优化算法"""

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


def predict_with_seed_thresholds(test_embeddings, seed_index, seed_labels, registry, default_threshold=0.5):
    predictions = []
    for i in range(len(test_embeddings)):
        test_emb = test_embeddings[i].reshape(1, -1).astype('float32')
        dists, indices = seed_index.search(test_emb, top_k=1, n_probe=50)
        top_dist, top_idx = float(dists[0, 0]), int(indices[0, 0])
        threshold = registry.get_threshold(top_idx) or default_threshold
        predictions.append(int(seed_labels[top_idx]) if top_dist >= threshold else -1)
    return np.array(predictions)


def predict_with_unified_threshold(test_embeddings, seed_index, seed_labels, threshold):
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


def run_v2_experiment():
    logger.info("=" * 80)
    logger.info("V2实验：改进的precision-scan阈值优化算法")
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
    
    model = ModelRegistry.create("bge-small-zh")
    dimension = model.get_model_info()["dimension"]
    
    # 种子样本
    seed_size = 300
    seed_df = select_seed_samples(train_df, seed_size)
    seed_texts = seed_df["text"].tolist()
    seed_labels = seed_df["labels"].values
    logger.info(f"编码种子样本 ({len(seed_texts)} 条)...")
    seed_embeddings = model.encode(seed_texts, batch_size=64, show_progress=True)
    
    # 全量检索库
    corpus_texts = train_df["text"].tolist()
    corpus_labels = train_df["labels"].values
    logger.info(f"编码检索库 ({len(corpus_texts):,} 条)...")
    corpus_embeddings = model.encode(corpus_texts, batch_size=64, show_progress=True)
    
    # 构建检索索引
    corpus_index = FaissIndexManager(dimension=dimension)
    corpus_index.build_index(corpus_embeddings)
    search_fn = lambda query, top_k: corpus_index.search(query, top_k=top_k, n_probe=50)
    
    # 种子索引
    seed_index = FaissIndexManager(dimension=dimension)
    seed_index.build_index(seed_embeddings)
    
    # 测试集
    test_texts = test_df["text"].tolist()
    test_labels_arr = test_df["labels"].values
    test_sample_size = min(2000, len(test_texts))
    logger.info(f"编码测试集 ({test_sample_size} 条)...")
    test_embeddings = model.encode(test_texts[:test_sample_size], batch_size=64, show_progress=True)
    test_labels_subset = test_labels_arr[:test_sample_size]
    
    # V2参数扫描
    configs = [
        {"target_precision": 0.90, "search_k": 200},
        {"target_precision": 0.80, "search_k": 200},
        {"target_precision": 0.70, "search_k": 200},
        {"target_precision": 0.60, "search_k": 200},
        {"target_precision": 0.50, "search_k": 200},
        {"target_precision": 0.80, "search_k": 500},
        {"target_precision": 0.70, "search_k": 500},
        {"target_precision": 0.60, "search_k": 500},
    ]
    
    results = []
    
    for i, cfg in enumerate(configs):
        logger.info(f"\n--- 配置 {i+1}/{len(configs)}: target_precision={cfg['target_precision']}, search_k={cfg['search_k']} ---")
        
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
        
        # 独立阈值评估
        pred_seed = predict_with_seed_thresholds(test_embeddings, seed_index, seed_labels, registry)
        seed_metrics = evaluate(pred_seed, test_labels_subset)
        
        # 最优统一阈值
        best_uf1, best_ut, best_um = 0, 0.5, {}
        for t in np.arange(0.3, 0.99, 0.01):
            pred_u = predict_with_unified_threshold(test_embeddings, seed_index, seed_labels, t)
            m = evaluate(pred_u, test_labels_subset)
            if m['f1'] > best_uf1:
                best_uf1, best_ut, best_um = m['f1'], float(t), m
        
        result = {
            'config': cfg,
            'threshold_stats': {'mean': stats['threshold_mean'], 'std': stats['threshold_std'],
                               'precision_mean': stats['precision_mean']},
            'independent': seed_metrics,
            'unified': {**best_um, 'threshold': best_ut}
        }
        results.append(result)
        
        logger.info(f"独立: cov={seed_metrics['coverage']:.4f}, acc={seed_metrics['accuracy']:.4f}, F1={seed_metrics['f1']:.4f}")
        logger.info(f"统一: thr={best_ut:.2f}, cov={best_um['coverage']:.4f}, acc={best_um['accuracy']:.4f}, F1={best_um['f1']:.4f}")
    
    # 保存
    output_path = Path("experiments/v2_sweep")
    output_path.mkdir(parents=True, exist_ok=True)
    with open(output_path / "results.json", 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    # 汇总表
    logger.success("\n" + "=" * 110)
    logger.success("V2实验结果汇总 (precision-scan算法)")
    logger.success("=" * 110)
    logger.success(f"{'#':<3} {'target_prec':>11} {'search_k':>9} {'阈值mean':>8} {'独立cov':>8} {'独立acc':>8} {'独立F1':>8} {'统一thr':>8} {'统一F1':>8} {'F1提升':>8}")
    logger.success("-" * 110)
    for i, r in enumerate(results):
        c = r['config']
        ts = r['threshold_stats']
        si = r['independent']
        su = r['unified']
        f1_diff = si['f1'] - su['f1']
        logger.success(f"{i+1:<3} {c['target_precision']:>11.2f} {c['search_k']:>9d} {ts['mean']:>8.4f} {si['coverage']:>8.4f} {si['accuracy']:>8.4f} {si['f1']:>8.4f} {su['threshold']:>8.2f} {su['f1']:>8.4f} {f1_diff:>+8.4f}")
    
    logger.success(f"\n结果保存在: {output_path}")
    return results


if __name__ == "__main__":
    run_v2_experiment()
