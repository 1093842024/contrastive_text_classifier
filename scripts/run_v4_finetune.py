"""V4微调实验：在最优区间精细搜索"""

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


def predict_multi_seed_voting(test_embeddings, seed_index, seed_labels, registry, top_k_seeds=10, default_threshold=0.5):
    predictions = []
    for i in range(len(test_embeddings)):
        test_emb = test_embeddings[i].reshape(1, -1).astype('float32')
        dists, indices = seed_index.search(test_emb, top_k=top_k_seeds, n_probe=50)
        votes = Counter()
        for j in range(top_k_seeds):
            sim = float(dists[0, j])
            seed_idx = int(indices[0, j])
            threshold = registry.get_threshold(seed_idx) or default_threshold
            if sim >= threshold:
                label = int(seed_labels[seed_idx])
                votes[label] += sim
        predictions.append(votes.most_common(1)[0][0] if votes else -1)
    return np.array(predictions)


def predict_unified(test_embeddings, seed_index, seed_labels, threshold):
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


def run_v4():
    logger.info("=" * 80)
    logger.info("V4微调实验")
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
    
    corpus_texts = train_df["text"].tolist()
    corpus_labels = train_df["labels"].values
    logger.info(f"编码检索库 ({len(corpus_texts):,} 条)...")
    corpus_embeddings = model.encode(corpus_texts, batch_size=64, show_progress=True)
    
    test_texts = test_df["text"].tolist()
    test_labels_arr = test_df["labels"].values
    test_sample_size = min(2000, len(test_texts))
    logger.info(f"编码测试集 ({test_sample_size} 条)...")
    test_embeddings = model.encode(test_texts[:test_sample_size], batch_size=64, show_progress=True)
    test_labels_subset = test_labels_arr[:test_sample_size]
    
    # 微调配置
    configs = [
        {"seed_size": 1500, "target_precision": 0.40, "search_k": 300, "vote_k": 10},
        {"seed_size": 1500, "target_precision": 0.35, "search_k": 300, "vote_k": 10},
        {"seed_size": 2000, "target_precision": 0.45, "search_k": 300, "vote_k": 10},
        {"seed_size": 2000, "target_precision": 0.35, "search_k": 300, "vote_k": 10},
        {"seed_size": 2000, "target_precision": 0.40, "search_k": 500, "vote_k": 10},
        {"seed_size": 2000, "target_precision": 0.40, "search_k": 300, "vote_k": 15},
        {"seed_size": 2000, "target_precision": 0.40, "search_k": 300, "vote_k": 20},
        {"seed_size": 3000, "target_precision": 0.40, "search_k": 300, "vote_k": 10},
        {"seed_size": 3000, "target_precision": 0.35, "search_k": 300, "vote_k": 10},
    ]
    
    results = []
    
    for i, cfg in enumerate(configs):
        logger.info(f"\n--- 配置 {i+1}/{len(configs)}: {cfg} ---")
        
        seed_df = select_seed_samples(train_df, cfg['seed_size'])
        seed_texts = seed_df["text"].tolist()
        seed_labels = seed_df["labels"].values
        logger.info(f"编码种子 ({len(seed_texts)} 条)...")
        seed_embeddings = model.encode(seed_texts, batch_size=64, show_progress=True)
        
        corpus_index = FaissIndexManager(dimension=dimension)
        corpus_index.build_index(corpus_embeddings)
        search_fn = lambda query, top_k: corpus_index.search(query, top_k=top_k, n_probe=50)
        
        seed_index = FaissIndexManager(dimension=dimension)
        seed_index.build_index(seed_embeddings)
        
        optimizer = SeedThresholdOptimizerV2(
            target_precision=cfg['target_precision'],
            search_k=cfg['search_k'],
            min_correct=3, fallback_strategy="percentile"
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
        
        # 多种子投票
        pred_vote = predict_multi_seed_voting(
            test_embeddings, seed_index, seed_labels, registry, top_k_seeds=cfg['vote_k'])
        vote_metrics = evaluate(pred_vote, test_labels_subset)
        
        # 统一阈值
        best_uf1, best_ut, best_um = 0, 0.5, {}
        for t in np.arange(0.3, 0.99, 0.01):
            pred_u = predict_unified(test_embeddings, seed_index, seed_labels, t)
            m = evaluate(pred_u, test_labels_subset)
            if m['f1'] > best_uf1:
                best_uf1, best_ut, best_um = m['f1'], float(t), m
        
        result = {
            'config': cfg,
            'threshold_stats': {'mean': stats['threshold_mean'], 'std': stats['threshold_std'],
                               'precision_mean': stats['precision_mean']},
            'vote': vote_metrics,
            'unified': {**best_um, 'threshold': best_ut}
        }
        results.append(result)
        
        logger.info(f"投票k={cfg['vote_k']}: cov={vote_metrics['coverage']:.4f}, acc={vote_metrics['accuracy']:.4f}, F1={vote_metrics['f1']:.4f}")
        logger.info(f"统一: thr={best_ut:.2f}, F1={best_um['f1']:.4f}, diff={vote_metrics['f1']-best_um['f1']:+.4f}")
    
    # 保存
    output_path = Path("experiments/v4_finetune")
    output_path.mkdir(parents=True, exist_ok=True)
    with open(output_path / "results.json", 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    # 汇总
    logger.success("\n" + "=" * 100)
    logger.success("V4微调结果")
    logger.success("=" * 100)
    logger.success(f"{'#':<3} {'seeds':>6} {'tgt_p':>5} {'s_k':>4} {'v_k':>4} {'阈值μ':>7} {'vcov':>6} {'vacc':>6} {'vF1':>6} {'统F1':>6} {'diff':>7}")
    logger.success("-" * 100)
    for i, r in enumerate(results):
        c = r['config']
        ts = r['threshold_stats']
        v = r['vote']
        u = r['unified']
        diff = v['f1'] - u['f1']
        logger.success(f"{i+1:<3} {c['seed_size']:>6d} {c['target_precision']:>5.2f} {c['search_k']:>4d} {c['vote_k']:>4d} {ts['mean']:>7.4f} {v['coverage']:>6.4f} {v['accuracy']:>6.4f} {v['f1']:>6.4f} {u['f1']:>6.4f} {diff:>+7.4f}")
    
    # 找最优
    best_idx = max(range(len(results)), key=lambda i: results[i]['vote']['f1'])
    best = results[best_idx]
    logger.success(f"\n最优配置: #{best_idx+1} - F1={best['vote']['f1']:.4f}")
    logger.success(f"  seeds={best['config']['seed_size']}, target_prec={best['config']['target_precision']}, vote_k={best['config']['vote_k']}")
    logger.success(f"  coverage={best['vote']['coverage']:.4f}, accuracy={best['vote']['accuracy']:.4f}")
    
    return results


if __name__ == "__main__":
    run_v4()
