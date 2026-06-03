"""V8实验：种子扩充 + 验证集阈值优化（多模型版）

两个核心优化方向：
1. 方向1：迭代种子扩充 - 为每个标签注册更多高质量种子，提高召回率
2. 方向2：验证集阈值优化 - 在验证集上直接优化每条种子的阈值，
   在保证精度的前提下最大化单条种子的召回量

对比基线：
- 统一阈值（仅作为参考基线）
- V2 corpus-based 阈值优化（当前最优方案）

模型：bge-small-zh, Qwen3-Embedding-0.6B, BGE-M3, Dmeta-embedding-zh-small
"""

from pathlib import Path
import numpy as np
import pandas as pd
import json
import sys
import time
import gc
import torch
from collections import Counter

sys.path.insert(0, str(Path(__file__).parent.parent))

from loguru import logger
from tqdm import tqdm

from src.utils.config import load_config
from src.models.embeddings import ModelRegistry, get_best_device
from src.data.dataset import download_tnews_dataset, load_raw_dataset, prepare_dataset
from src.data.preprocessing import split_dataset
from src.data.seed_expander import IterativeSeedExpander
from src.retrieval.faiss_index import FaissIndexManager
from src.threshold.seed_optimizer_v2 import SeedThresholdOptimizerV2
from src.threshold.validation_optimizer import ValidationBasedThresholdOptimizer
from src.threshold.registry import SeedThresholdRegistry


# ============================================================
# 模型配置
# ============================================================

MODELS_CONFIG = {
    "bge-small-zh": {
        "family": "BGE", "dim": 512, "desc": "BAAI BGE small (基线)",
    },
    "Qwen3-Embedding-0.6B": {
        "family": "Qwen3", "dim": 1024, "desc": "Qwen3-Embedding 0.6B (SOTA轻量)",
    },
    "BGE-M3": {
        "family": "BGE-M3", "dim": 1024, "desc": "BGE-M3 多功能",
    },
    "Dmeta-embedding-zh-small": {
        "family": "DMetaSoul", "dim": 768, "desc": "Dmeta-embedding-zh-small (中文专用轻量)",
    },
}


# ============================================================
# 通用工具函数
# ============================================================

def select_seed_samples(train_df, seed_size, random_state=42):
    """随机均匀抽样种子（基线方法）"""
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


def evaluate(predictions, true_labels):
    """评估预测结果"""
    coverage = (predictions != -1).sum() / len(predictions)
    classified = predictions != -1
    accuracy = (predictions[classified] == true_labels[classified]).sum() / max(classified.sum(), 1)
    f1 = 2 * accuracy * coverage / (accuracy + coverage) if (accuracy + coverage) > 0 else 0
    return {'coverage': float(coverage), 'accuracy': float(accuracy), 'f1': float(f1),
            'n_classified': int(classified.sum()), 'n_total': int(len(predictions))}


def evaluate_per_label(predictions, true_labels, n_labels):
    """每个类别的覆盖率和准确率"""
    per_label = {}
    for label in range(n_labels):
        mask = true_labels == label
        if mask.sum() == 0:
            continue
        pred_sub = predictions[mask]
        coverage = (pred_sub != -1).sum() / len(pred_sub)
        classified = pred_sub != -1
        accuracy = (pred_sub[classified] == label).sum() / max(classified.sum(), 1)
        per_label[int(label)] = {'coverage': float(coverage), 'accuracy': float(accuracy), 'n_samples': int(mask.sum())}
    return per_label


def predict_multi_seed_voting(test_embeddings, seed_index, seed_labels, registry,
                               top_k_seeds=10, default_threshold=0.5):
    """多种子投票预测"""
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
    """统一阈值预测"""
    predictions = []
    for i in range(len(test_embeddings)):
        test_emb = test_embeddings[i].reshape(1, -1).astype('float32')
        dists, indices = seed_index.search(test_emb, top_k=1, n_probe=50)
        top_dist, top_idx = float(dists[0, 0]), int(indices[0, 0])
        predictions.append(int(seed_labels[top_idx]) if top_dist >= threshold else -1)
    return np.array(predictions)


def build_and_evaluate(
    model, train_df, seed_df, test_embeddings, test_labels,
    threshold_method='validation',
    target_precision=0.70,
    search_k=300,
    vote_k=10,
    val_embeddings=None,
    val_labels=None,
):
    """构建完整pipeline并评估"""
    dimension = model.get_model_info()["dimension"]

    corpus_texts = train_df["text"].tolist()
    corpus_labels = train_df["labels"].values
    corpus_embeddings = model.encode(corpus_texts, batch_size=64, show_progress=False, use_cache=True)

    seed_texts = seed_df["text"].tolist()
    seed_labels = seed_df["labels"].values
    seed_embeddings = model.encode(seed_texts, batch_size=64, show_progress=False, use_cache=True)

    # 构建种子索引
    seed_index = FaissIndexManager(dimension=dimension)
    seed_index.build_index(seed_embeddings)

    # 阈值优化
    registry = SeedThresholdRegistry()

    if threshold_method == 'validation':
        optimizer = ValidationBasedThresholdOptimizer(
            target_precision=target_precision,
            min_samples=3,
            min_threshold=0.3,
            max_threshold=0.99,
        )
        seed_thresholds = optimizer.optimize(
            seed_embeddings=seed_embeddings,
            seed_labels=seed_labels,
            val_embeddings=val_embeddings,
            val_labels=val_labels,
            seed_index_search_fn=lambda q, top_k=1: seed_index.search(q, top_k=top_k, n_probe=50),
        )
        for idx, result in seed_thresholds.items():
            registry.register(
                seed_index=idx, label=int(seed_labels[idx]),
                threshold=result['threshold'], precision=result['precision'],
                recall_k=result.get('n_pass', 0),
                search_history=[],
            )

    elif threshold_method == 'corpus':
        corpus_index = FaissIndexManager(dimension=dimension)
        corpus_index.build_index(corpus_embeddings)
        search_fn = lambda query, top_k: corpus_index.search(query, top_k=top_k, n_probe=50)

        optimizer = SeedThresholdOptimizerV2(
            target_precision=target_precision,
            search_k=search_k,
            min_correct=3,
            fallback_strategy="percentile",
        )
        seed_thresholds = optimizer.optimize_all_seeds(
            seed_embeddings=seed_embeddings, seed_labels=seed_labels,
            index_search_fn=search_fn, corpus_labels=corpus_labels,
            show_progress=False,
        )
        for idx, result in seed_thresholds.items():
            registry.register(
                seed_index=idx, label=int(seed_labels[idx]),
                threshold=result['threshold'], precision=result['precision'],
                recall_k=result.get('recall_k', 0),
                search_history=result.get('search_history', []),
            )

    stats = registry.get_statistics()

    # 多种子投票评估
    pred_vote = predict_multi_seed_voting(
        test_embeddings, seed_index, seed_labels, registry, top_k_seeds=vote_k)
    vote_metrics = evaluate(pred_vote, test_labels)

    # 统一阈值基线
    best_uf1, best_ut, best_um = 0, 0.5, {}
    for t in np.arange(0.3, 0.99, 0.01):
        pred_u = predict_unified(test_embeddings, seed_index, seed_labels, t)
        m = evaluate(pred_u, test_labels)
        if m['f1'] > best_uf1:
            best_uf1, best_ut, best_um = m['f1'], float(t), m

    return {
        'vote': vote_metrics,
        'unified': {**best_um, 'threshold': best_ut},
        'threshold_stats': {
            'mean': stats['threshold_mean'],
            'std': stats['threshold_std'],
            'precision_mean': stats['precision_mean'],
        },
        'predictions': pred_vote,
        'seed_size_actual': len(seed_df),
        'registry': registry,
    }


# ============================================================
# 实验A：验证集阈值优化 vs Corpus阈值优化
# ============================================================

def run_experiment_a(model, train_df, val_df, test_embeddings, test_labels, corpus_embeddings):
    """实验A：对比验证集阈值优化 vs Corpus阈值优化"""
    logger.info("=" * 80)
    logger.info("实验A：验证集阈值优化 vs Corpus阈值优化")
    logger.info("=" * 80)

    seed_size = 2000
    vote_k = 10

    val_texts = val_df["text"].tolist()
    val_labels_arr = val_df["labels"].values
    logger.info(f"编码验证集 ({len(val_texts)} 条)...")
    val_embeddings = model.encode(val_texts, batch_size=64, show_progress=True, use_cache=True)

    seed_df = select_seed_samples(train_df, seed_size)

    results = []

    # A1: Corpus阈值优化 (V2方法, 不同target_precision)
    for target_prec in [0.40, 0.35, 0.30]:
        logger.info(f"\n--- A1: Corpus优化, target_prec={target_prec} ---")
        result = build_and_evaluate(
            model, train_df, seed_df, test_embeddings, test_labels,
            threshold_method='corpus',
            target_precision=target_prec,
            search_k=300,
            vote_k=vote_k,
        )
        result['strategy'] = f'corpus_tp{target_prec}'
        result['threshold_method'] = 'corpus'
        result['target_precision'] = target_prec
        results.append(result)
        v = result['vote']
        logger.info(f"  cov={v['coverage']:.4f}, acc={v['accuracy']:.4f}, F1={v['f1']:.4f}")

    # A2: 验证集阈值优化 (不同target_precision)
    for target_prec in [0.70, 0.65, 0.60, 0.55, 0.50]:
        logger.info(f"\n--- A2: 验证集优化, target_prec={target_prec} ---")
        result = build_and_evaluate(
            model, train_df, seed_df, test_embeddings, test_labels,
            threshold_method='validation',
            target_precision=target_prec,
            vote_k=vote_k,
            val_embeddings=val_embeddings,
            val_labels=val_labels_arr,
        )
        result['strategy'] = f'validation_tp{target_prec}'
        result['threshold_method'] = 'validation'
        result['target_precision'] = target_prec
        results.append(result)
        v = result['vote']
        logger.info(f"  cov={v['coverage']:.4f}, acc={v['accuracy']:.4f}, F1={v['f1']:.4f}")

    return results


# ============================================================
# 实验B：迭代种子扩充
# ============================================================

def run_experiment_b(model, train_df, val_df, test_embeddings, test_labels, corpus_embeddings):
    """实验B：迭代种子扩充 + 验证集阈值优化"""
    logger.info("=" * 80)
    logger.info("实验B：迭代种子扩充 + 验证集阈值优化")
    logger.info("=" * 80)

    vote_k = 10
    target_prec = 0.60

    val_texts = val_df["text"].tolist()
    val_labels_arr = val_df["labels"].values
    logger.info(f"编码验证集 ({len(val_texts)} 条)...")
    val_embeddings = model.encode(val_texts, batch_size=64, show_progress=True, use_cache=True)

    results = []

    # B1: 随机种子 (不同数量)
    for seed_size in [500, 1000, 2000, 3000]:
        logger.info(f"\n--- B1: 随机种子, size={seed_size} ---")
        seed_df = select_seed_samples(train_df, seed_size)
        result = build_and_evaluate(
            model, train_df, seed_df, test_embeddings, test_labels,
            threshold_method='validation',
            target_precision=target_prec,
            vote_k=vote_k,
            val_embeddings=val_embeddings,
            val_labels=val_labels_arr,
        )
        result['strategy'] = f'random_{seed_size}'
        result['seed_method'] = 'random'
        results.append(result)
        v = result['vote']
        logger.info(f"  seeds={len(seed_df)}, cov={v['coverage']:.4f}, acc={v['accuracy']:.4f}, F1={v['f1']:.4f}")

    # B2: 聚类种子 (不同数量)
    expander = IterativeSeedExpander(
        initial_seeds_per_label=20,
        n_subclusters=5,
        target_coverage=0.85,
        max_iterations=3,
        boost_factor=1.5,
    )

    for seeds_per_label in [20, 40, 60, 80]:
        logger.info(f"\n--- B2: 聚类种子, seeds_per_label={seeds_per_label} ---")
        expander.initial_seeds_per_label = seeds_per_label
        seed_df = expander.select_initial_seeds(train_df, corpus_embeddings)
        result = build_and_evaluate(
            model, train_df, seed_df, test_embeddings, test_labels,
            threshold_method='validation',
            target_precision=target_prec,
            vote_k=vote_k,
            val_embeddings=val_embeddings,
            val_labels=val_labels_arr,
        )
        result['strategy'] = f'cluster_spl{seeds_per_label}'
        result['seed_method'] = 'cluster'
        results.append(result)
        v = result['vote']
        logger.info(f"  seeds={len(seed_df)}, cov={v['coverage']:.4f}, acc={v['accuracy']:.4f}, F1={v['f1']:.4f}")

    # B3: 迭代扩充种子
    logger.info(f"\n--- B3: 迭代扩充种子 ---")
    expander = IterativeSeedExpander(
        initial_seeds_per_label=20,
        n_subclusters=5,
        target_coverage=0.85,
        max_iterations=3,
        boost_factor=1.5,
    )

    seed_df = expander.select_initial_seeds(train_df, corpus_embeddings)
    n_labels = train_df['labels'].nunique()

    for iteration in range(expander.max_iterations + 1):
        logger.info(f"\n  迭代 {iteration}: {len(seed_df)} 种子")

        result = build_and_evaluate(
            model, train_df, seed_df, test_embeddings, test_labels,
            threshold_method='validation',
            target_precision=target_prec,
            vote_k=vote_k,
            val_embeddings=val_embeddings,
            val_labels=val_labels_arr,
        )

        per_label = evaluate_per_label(result['predictions'], test_labels, n_labels)

        result['strategy'] = f'iter_{iteration}'
        result['seed_method'] = 'iterative'
        result['iteration'] = iteration
        result['per_label'] = per_label
        results.append(result)

        v = result['vote']
        logger.info(f"  cov={v['coverage']:.4f}, acc={v['accuracy']:.4f}, F1={v['f1']:.4f}")

        low_cov = [l for l, m in per_label.items() if m['coverage'] < expander.target_coverage]
        if not low_cov:
            logger.info(f"  所有类别覆盖率 >= {expander.target_coverage}, 停止迭代")
            break

        seed_df = expander.expand_seeds(train_df, corpus_embeddings, seed_df, per_label)

    return results


# ============================================================
# 实验C：联合优化 - 最优种子 + 最优阈值
# ============================================================

def run_experiment_c(model, train_df, val_df, test_embeddings, test_labels, corpus_embeddings):
    """实验C：联合优化 - 在最优种子策略下搜索最优阈值参数"""
    logger.info("=" * 80)
    logger.info("实验C：联合优化 - 最优种子策略 + 最优阈值参数")
    logger.info("=" * 80)

    vote_k = 10

    val_texts = val_df["text"].tolist()
    val_labels_arr = val_df["labels"].values
    logger.info(f"编码验证集 ({len(val_texts)} 条)...")
    val_embeddings = model.encode(val_texts, batch_size=64, show_progress=True, use_cache=True)

    results = []

    seed_configs = [
        {'method': 'random', 'size': 3000},
        {'method': 'cluster', 'seeds_per_label': 60},
        {'method': 'cluster', 'seeds_per_label': 80},
    ]

    threshold_configs = [
        {'method': 'validation', 'target_precision': 0.60},
        {'method': 'validation', 'target_precision': 0.55},
        {'method': 'validation', 'target_precision': 0.50},
        {'method': 'corpus', 'target_precision': 0.35},
        {'method': 'corpus', 'target_precision': 0.30},
    ]

    expander = IterativeSeedExpander(initial_seeds_per_label=60, n_subclusters=5)

    for seed_cfg in seed_configs:
        if seed_cfg['method'] == 'random':
            seed_df = select_seed_samples(train_df, seed_cfg['size'])
        else:
            expander.initial_seeds_per_label = seed_cfg['seeds_per_label']
            seed_df = expander.select_initial_seeds(train_df, corpus_embeddings)

        for thr_cfg in threshold_configs:
            name = f"{seed_cfg['method']}_s{seed_cfg.get('size', seed_cfg.get('seeds_per_label', 0))}_{thr_cfg['method']}_tp{thr_cfg['target_precision']}"
            logger.info(f"\n--- C: {name} ---")

            result = build_and_evaluate(
                model, train_df, seed_df, test_embeddings, test_labels,
                threshold_method=thr_cfg['method'],
                target_precision=thr_cfg['target_precision'],
                search_k=300,
                vote_k=vote_k,
                val_embeddings=val_embeddings,
                val_labels=val_labels_arr,
            )
            result['strategy'] = name
            result['seed_config'] = seed_cfg
            result['threshold_config'] = thr_cfg
            results.append(result)

            v = result['vote']
            u = result['unified']
            logger.info(f"  vote: cov={v['coverage']:.4f}, acc={v['accuracy']:.4f}, F1={v['f1']:.4f}")
            logger.info(f"  unified: F1={u['f1']:.4f}, diff={v['f1']-u['f1']:+.4f}")

    return results


# ============================================================
# 结果序列化辅助
# ============================================================

def serialize_results(results_list):
    """将结果列表序列化为可JSON化的格式"""
    serialized = []
    for r in results_list:
        item = {
            'strategy': r.get('strategy', ''),
            'threshold_method': r.get('threshold_method', ''),
            'target_precision': r.get('target_precision', None),
            'seed_size_actual': r['seed_size_actual'],
            'vote': r['vote'],
            'unified': r['unified'],
            'threshold_stats': r['threshold_stats'],
        }
        if 'seed_method' in r:
            item['seed_method'] = r['seed_method']
        if 'iteration' in r:
            item['iteration'] = r['iteration']
        if 'seed_config' in r:
            item['seed_config'] = r['seed_config']
        if 'threshold_config' in r:
            item['threshold_config'] = r['threshold_config']
        if 'per_label' in r:
            item['per_label'] = {str(k): v for k, v in r['per_label'].items()}
        serialized.append(item)
    return serialized


# ============================================================
# 主函数
# ============================================================

def main():
    logger.info("=" * 100)
    logger.info("V8 实验：种子扩充 + 验证集阈值优化（多模型版）")
    logger.info(f"推理设备: {get_best_device()}")
    logger.info("=" * 100)

    # 数据加载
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

    logger.info(f"数据: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")

    test_texts = test_df["text"].tolist()
    test_labels_arr = test_df["labels"].values
    test_sample_size = min(2000, len(test_texts))

    cache_dir = "data/embeddings_cache"
    all_results = {}

    for model_name, model_cfg in MODELS_CONFIG.items():
        logger.info(f"\n{'='*80}")
        logger.info(f"模型: {model_name} ({model_cfg['desc']})")
        logger.info(f"{'='*80}")

        # 加载模型
        try:
            model = ModelRegistry.create(model_name, cache_dir=cache_dir)
        except Exception as e:
            logger.error(f"  模型加载失败: {e}")
            all_results[model_name] = {
                "model_name": model_name,
                "family": model_cfg["family"],
                "dimension": model_cfg["dim"],
                "description": model_cfg["desc"],
                "error": str(e),
            }
            continue

        model_info = model.get_model_info()
        logger.info(f"  设备: {model_info['device']}, 缓存: {model_info['cache_enabled']}")

        # 编码测试集
        logger.info(f"编码测试集 ({test_sample_size} 条)...")
        test_embeddings = model.encode(test_texts[:test_sample_size], batch_size=64, show_progress=True, use_cache=True)
        test_labels_subset = test_labels_arr[:test_sample_size]

        # 编码检索库（用于聚类种子选择）
        corpus_texts = train_df["text"].tolist()
        corpus_labels = train_df["labels"].values
        logger.info(f"编码检索库 ({len(corpus_texts)} 条)...")
        corpus_embeddings = model.encode(corpus_texts, batch_size=64, show_progress=True, use_cache=True)

        model_results = {
            "model_name": model_name,
            "family": model_cfg["family"],
            "dimension": model_cfg["dim"],
            "description": model_cfg["desc"],
            "device": model_info["device"],
            "test_set_size": test_sample_size,
        }

        # 实验A：阈值优化方法对比
        try:
            a_results = run_experiment_a(model, train_df, val_df, test_embeddings, test_labels_subset, corpus_embeddings)
            model_results['A'] = serialize_results(a_results)
        except Exception as e:
            logger.error(f"实验A失败: {e}")
            import traceback; traceback.print_exc()
            model_results['A'] = str(e)

        # 实验B：种子扩充
        try:
            b_results = run_experiment_b(model, train_df, val_df, test_embeddings, test_labels_subset, corpus_embeddings)
            model_results['B'] = serialize_results(b_results)
        except Exception as e:
            logger.error(f"实验B失败: {e}")
            import traceback; traceback.print_exc()
            model_results['B'] = str(e)

        # 实验C：联合优化
        try:
            c_results = run_experiment_c(model, train_df, val_df, test_embeddings, test_labels_subset, corpus_embeddings)
            model_results['C'] = serialize_results(c_results)
        except Exception as e:
            logger.error(f"实验C失败: {e}")
            import traceback; traceback.print_exc()
            model_results['C'] = str(e)

        all_results[model_name] = model_results

        # 释放模型显存
        del model
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    # 保存结果
    output_path = Path("experiments/v8_seed_threshold_optimization")
    output_path.mkdir(parents=True, exist_ok=True)
    with open(output_path / "results.json", 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)

    # ============================================================
    # 汇总
    # ============================================================
    logger.success("\n" + "=" * 100)
    logger.success("V8 实验结果汇总（多模型版）")
    logger.success("=" * 100)

    for model_name, md in all_results.items():
        if "error" in md and "A" not in md:
            logger.success(f"\n模型 {model_name}: 加载失败 ({md.get('error', 'unknown')})")
            continue

        logger.success(f"\n{'='*60}")
        logger.success(f"模型: {model_name} ({md.get('description', '')})")
        logger.success(f"{'='*60}")

        # 实验A汇总
        if isinstance(md.get('A'), list):
            logger.success(f"\n  --- 实验A：阈值优化方法对比 ---")
            logger.success(f"  {'策略':<25} {'种子数':>6} {'阈值μ':>7} {'cov':>6} {'acc':>6} {'F1':>6} {'统F1':>6} {'diff':>7}")
            logger.success("  " + "-" * 95)
            for r in md['A']:
                v = r['vote']
                u = r['unified']
                diff = v['f1'] - u['f1']
                ts = r['threshold_stats']
                logger.success(
                    f"  {r['strategy']:<25} {r['seed_size_actual']:>6} {ts['mean']:>7.4f} "
                    f"{v['coverage']:>6.4f} {v['accuracy']:>6.4f} {v['f1']:>6.4f} "
                    f"{u['f1']:>6.4f} {diff:>+7.4f}"
                )

        # 实验B汇总
        if isinstance(md.get('B'), list):
            logger.success(f"\n  --- 实验B：种子扩充 ---")
            logger.success(f"  {'策略':<20} {'种子数':>6} {'阈值μ':>7} {'cov':>6} {'acc':>6} {'F1':>6}")
            logger.success("  " + "-" * 75)
            for r in md['B']:
                v = r['vote']
                ts = r['threshold_stats']
                logger.success(
                    f"  {r['strategy']:<20} {r['seed_size_actual']:>6} {ts['mean']:>7.4f} "
                    f"{v['coverage']:>6.4f} {v['accuracy']:>6.4f} {v['f1']:>6.4f}"
                )

        # 实验C汇总
        if isinstance(md.get('C'), list):
            logger.success(f"\n  --- 实验C：联合优化 ---")
            logger.success(f"  {'策略':<40} {'种子数':>6} {'cov':>6} {'acc':>6} {'F1':>6} {'统F1':>6}")
            logger.success("  " + "-" * 105)
            for r in md['C']:
                v = r['vote']
                u = r['unified']
                logger.success(
                    f"  {r['strategy']:<40} {r['seed_size_actual']:>6} "
                    f"{v['coverage']:>6.4f} {v['accuracy']:>6.4f} {v['f1']:>6.4f} {u['f1']:>6.4f}"
                )

    # 跨模型最佳结果对比
    logger.success(f"\n{'='*100}")
    logger.success("跨模型最佳结果对比")
    logger.success(f"{'='*100}")
    logger.success(f"{'模型':<28} {'家族':<8} {'维度':>4} {'最佳策略':<40} {'cov':>6} {'acc':>6} {'F1':>6}")
    logger.success("-" * 110)

    for model_name, md in all_results.items():
        if "error" in md and "A" not in md:
            continue
        best_f1 = 0
        best_strategy = ""
        best_cov = 0
        best_acc = 0
        for exp_key in ['A', 'B', 'C']:
            results = md.get(exp_key, [])
            if isinstance(results, list):
                for r in results:
                    v = r.get('vote', {})
                    if v.get('f1', 0) > best_f1:
                        best_f1 = v['f1']
                        best_strategy = r.get('strategy', '')
                        best_cov = v['coverage']
                        best_acc = v['accuracy']
        if best_f1 > 0:
            logger.success(
                f"{model_name:<28} {md.get('family',''):<8} {md.get('dimension',0):>4} "
                f"{best_strategy:<40} {best_cov:>6.4f} {best_acc:>6.4f} {best_f1:>6.4f}"
            )

    logger.success(f"\n结果已保存到: {output_path / 'results.json'}")
    return all_results


if __name__ == "__main__":
    main()
