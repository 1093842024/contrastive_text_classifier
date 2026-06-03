"""V10实验：扩大种子数量到6000条，评估优化效果和增益

基于V9实验结论，当前架构天花板F1≈0.7007（gte-base-zh, 3000随机种子）。
V4实验发现"每增500种子，F1约+0.02"的线性关系，但该结论仅在1500-3000种子范围内验证。

V10实验目标：
1. 测试种子数量从3000扩展到4000/5000/6000时，F1是否继续线性增长
2. 对比corpus阈值和validation阈值在更大种子集上的表现
3. 同时测试Dmeta-embedding-zh-small（次优模型）的种子扩展效果
4. 确认6000种子是否可以突破F1≈0.70的天花板

最优配置（V9确认）：
- 模型：gte-base-zh
- 种子策略：随机均匀抽样
- 阈值方法：corpus (tp=0.35) + validation (tp=0.5)
- vote_k=15

测试集：全量 12667 条（与V6/V7/V9一致，确保可比性）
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

from src.models.embeddings import ModelRegistry, SentenceTransformerModel, get_best_device, EmbeddingCache
from src.data.dataset import load_raw_dataset, prepare_dataset
from src.data.preprocessing import split_dataset
from src.retrieval.faiss_index import FaissIndexManager
from src.threshold.seed_optimizer_v2 import SeedThresholdOptimizerV2
from src.threshold.validation_optimizer import ValidationBasedThresholdOptimizer
from src.threshold.registry import SeedThresholdRegistry


# ============================================================
# TNews 标签名称映射
# ============================================================
LABEL_NAMES = {
    0: "故事", 1: "文化", 2: "娱乐", 3: "体育", 4: "财经",
    5: "房产", 6: "汽车", 7: "教育", 8: "科技", 9: "军事",
    10: "旅游", 11: "世界", 12: "股票", 13: "农业", 14: "游戏"
}


# ============================================================
# 通用工具函数
# ============================================================

def select_seed_samples(train_df, seed_size, random_state=42):
    """随机均匀抽样种子"""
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
            'n_classified': int(classified.sum()), 'n_unclassified': int((~classified).sum())}


def evaluate_per_label(predictions, true_labels, n_labels):
    """按标签评估"""
    per_label = {}
    for label in range(n_labels):
        mask = (true_labels == label)
        if mask.sum() == 0:
            continue
        label_pred = predictions[mask]
        label_cov = (label_pred != -1).sum() / len(label_pred)
        label_classified = label_pred != -1
        label_acc = (label_pred[label_classified] == label).sum() / max(label_classified.sum(), 1)
        label_f1 = 2 * label_acc * label_cov / (label_acc + label_cov) if (label_acc + label_cov) > 0 else 0
        per_label[label] = {
            'coverage': float(label_cov), 'accuracy': float(label_acc), 'f1': float(label_f1),
            'n_samples': int(mask.sum()), 'name': LABEL_NAMES.get(label, str(label))
        }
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


def build_and_evaluate(model, train_df, seed_df, test_embeddings, test_labels,
                       target_precision=0.35, search_k=300, vote_k=10,
                       threshold_method="corpus", val_embeddings=None, val_labels=None):
    """构建索引并评估"""
    dimension = model.get_model_info()["dimension"]

    corpus_texts = train_df["text"].tolist()
    corpus_labels = train_df["labels"].values
    logger.info(f"  编码检索库 ({len(corpus_texts):,} 条)...")
    t0 = time.time()
    corpus_embeddings = model.encode(corpus_texts, batch_size=64, show_progress=True, use_cache=True)
    corpus_time = time.time() - t0
    logger.info(f"  检索库编码耗时: {corpus_time:.1f}s")

    seed_texts = seed_df["text"].tolist()
    seed_labels = seed_df["labels"].values
    logger.info(f"  编码种子 ({len(seed_texts):,} 条)...")
    t0 = time.time()
    seed_embeddings = model.encode(seed_texts, batch_size=64, show_progress=True, use_cache=True)
    seed_time = time.time() - t0
    logger.info(f"  种子编码耗时: {seed_time:.1f}s")

    corpus_index = FaissIndexManager(dimension=dimension)
    corpus_index.build_index(corpus_embeddings)
    search_fn = lambda query, top_k: corpus_index.search(query, top_k=top_k, n_probe=50)

    seed_index = FaissIndexManager(dimension=dimension)
    seed_index.build_index(seed_embeddings)

    # 阈值优化
    if threshold_method == "validation" and val_embeddings is not None and val_labels is not None:
        logger.info(f"  使用验证集阈值优化 (target_precision={target_precision})...")
        val_optimizer = ValidationBasedThresholdOptimizer(
            target_precision=target_precision,
            min_samples=3,
            threshold_step=0.005,
        )
        seed_search_fn = lambda query, top_k: seed_index.search(query, top_k=top_k, n_probe=50)
        seed_thresholds = val_optimizer.optimize(
            seed_embeddings=seed_embeddings,
            seed_labels=seed_labels,
            val_embeddings=val_embeddings,
            val_labels=val_labels,
            seed_index_search_fn=seed_search_fn,
        )
    else:
        logger.info(f"  使用corpus阈值优化 (target_precision={target_precision})...")
        optimizer = SeedThresholdOptimizerV2(
            target_precision=target_precision, search_k=search_k,
            min_correct=3, fallback_strategy="percentile"
        )
        seed_thresholds = optimizer.optimize_all_seeds(
            seed_embeddings=seed_embeddings, seed_labels=seed_labels,
            index_search_fn=search_fn, corpus_labels=corpus_labels,
            show_progress=True
        )

    registry = SeedThresholdRegistry()
    for idx, result in seed_thresholds.items():
        registry.register(
            seed_index=idx, label=int(seed_labels[idx]),
            threshold=result['threshold'],
            precision=result['precision'],
            recall_k=result.get('recall_k', 0)
        )

    # 独立阈值投票
    vote_predictions = predict_multi_seed_voting(
        test_embeddings, seed_index, seed_labels, registry,
        top_k_seeds=vote_k, default_threshold=0.5
    )

    # 评估
    vote_metrics = evaluate(vote_predictions, test_labels)

    threshold_stats = {
        'mean': float(np.mean([r['threshold'] for r in seed_thresholds.values()])),
        'std': float(np.std([r['threshold'] for r in seed_thresholds.values()])),
        'min': float(np.min([r['threshold'] for r in seed_thresholds.values()])),
        'max': float(np.max([r['threshold'] for r in seed_thresholds.values()])),
        'precision_mean': float(np.mean([r['precision'] for r in seed_thresholds.values()])),
    }

    return {
        'vote': vote_metrics,
        'predictions': vote_predictions,
        'threshold_stats': threshold_stats,
        'timing': {
            'corpus_encode_s': round(corpus_time, 1),
            'seed_encode_s': round(seed_time, 1),
        }
    }


def serialize_results(result):
    """序列化结果，去掉不可JSON化的字段"""
    clean = {}
    for k, v in result.items():
        if k == 'predictions':
            continue
        if isinstance(v, np.ndarray):
            clean[k] = v.tolist()
        elif isinstance(v, (np.integer,)):
            clean[k] = int(v)
        elif isinstance(v, (np.floating,)):
            clean[k] = float(v)
        else:
            clean[k] = v
    return clean


# ============================================================
# 主实验
# ============================================================

def main():
    logger.info("=" * 100)
    logger.info("V10实验：扩大种子数量到6000条")
    logger.info("=" * 100)

    # ============================================================
    # 1. 加载数据
    # ============================================================
    logger.info("\n[1] 加载数据...")
    df = load_raw_dataset('data/raw/tnews_raw.csv')
    df = prepare_dataset(df)
    train_df, val_df, test_df = split_dataset(df)

    train_texts = train_df["text"].tolist()
    train_labels = train_df["labels"].values
    test_texts = test_df["text"].tolist()
    test_labels = test_df["labels"].values
    val_texts = val_df["text"].tolist()
    val_labels = val_df["labels"].values
    n_labels = train_df['labels'].nunique()

    logger.info(f"训练集: {len(train_df)}, 验证集: {len(val_df)}, 测试集: {len(test_df)}")
    logger.info(f"类别数: {n_labels}")
    logger.info(f"训练集每类样本数: {train_df.groupby('labels').size().to_dict()}")

    all_results = {}

    # ============================================================
    # 2. GTE-base-zh 实验（最优模型）
    # ============================================================
    model_name = "gte-base-zh"
    logger.info(f"\n[2] 加载模型: {model_name}")
    model = ModelRegistry.create(model_name)
    dimension = model.get_model_info()["dimension"]
    device = model.device
    logger.info(f"模型维度: {dimension}, 设备: {device}")

    # 编码测试集和验证集（只编码一次）
    logger.info(f"  编码测试集 ({len(test_texts):,} 条)...")
    t0 = time.time()
    test_embeddings = model.encode(test_texts, batch_size=64, show_progress=True, use_cache=True)
    logger.info(f"  测试集编码耗时: {time.time() - t0:.1f}s")

    logger.info(f"  编码验证集 ({len(val_texts):,} 条)...")
    t0 = time.time()
    val_embeddings = model.encode(val_texts, batch_size=64, show_progress=True, use_cache=True)
    logger.info(f"  验证集编码耗时: {time.time() - t0:.1f}s")

    test_labels_arr = np.array(test_labels)
    val_labels_arr = np.array(val_labels)

    # ============================================================
    # 2a. GTE + 随机种子扩展实验
    # ============================================================
    logger.info("\n" + "=" * 100)
    logger.info("2a. GTE + 随机种子扩展实验 (3000→6000)")
    logger.info("=" * 100)

    seed_sizes = [3000, 4000, 5000, 6000]
    # V9最优配置: corpus tp=0.35, vote_k=15
    # V8最优配置: validation tp=0.5, vote_k=15
    configs = [
        {"threshold_method": "corpus", "target_precision": 0.35, "vote_k": 15, "search_k": 300},
        {"threshold_method": "corpus", "target_precision": 0.30, "vote_k": 15, "search_k": 300},
        {"threshold_method": "validation", "target_precision": 0.50, "vote_k": 15},
        {"threshold_method": "validation", "target_precision": 0.45, "vote_k": 15},
    ]

    gte_results = []

    for seed_size in seed_sizes:
        logger.info(f"\n--- 种子数: {seed_size} ---")
        seed_df = select_seed_samples(train_df, seed_size, random_state=42)
        logger.info(f"实际种子数: {len(seed_df)}, 每类: {seed_df.groupby('labels').size().to_dict()}")

        for config in configs:
            threshold_method = config["threshold_method"]
            target_prec = config["target_precision"]
            vote_k = config["vote_k"]
            search_k = config.get("search_k", 300)

            strategy = f"random_s{seed_size}_{threshold_method}_tp{target_prec}_vk{vote_k}"
            logger.info(f"\n策略: {strategy}")

            try:
                result = build_and_evaluate(
                    model=model, train_df=train_df, seed_df=seed_df,
                    test_embeddings=test_embeddings, test_labels=test_labels_arr,
                    target_precision=target_prec, search_k=search_k, vote_k=vote_k,
                    threshold_method=threshold_method,
                    val_embeddings=val_embeddings if threshold_method == "validation" else None,
                    val_labels=val_labels_arr if threshold_method == "validation" else None,
                )

                v = result['vote']
                ts = result['threshold_stats']
                per_label = evaluate_per_label(result['predictions'], test_labels_arr, n_labels)

                gte_results.append({
                    "strategy": strategy,
                    "seed_size": seed_size,
                    "threshold_method": threshold_method,
                    "target_precision": target_prec,
                    "vote_k": vote_k,
                    "vote": v,
                    "threshold_stats": ts,
                    "per_label": {str(k): v for k, v in per_label.items()},
                    "timing": result['timing'],
                })

                logger.info(
                    f"  覆盖率={v['coverage']:.4f}, 准确率={v['accuracy']:.4f}, "
                    f"F1={v['f1']:.4f}, 阈值均值={ts['mean']:.4f}"
                )
            except Exception as e:
                logger.error(f"  策略 {strategy} 失败: {e}")
                import traceback
                traceback.print_exc()

    all_results["gte_seed_expansion"] = {
        "model": model_name,
        "dimension": dimension,
        "device": device,
        "test_set_size": len(test_texts),
        "results": gte_results,
    }

    # 释放GTE模型
    del model
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    # ============================================================
    # 3. Dmeta-embedding-zh-small 实验（次优模型）
    # ============================================================
    model_name = "Dmeta-embedding-zh-small"
    logger.info(f"\n[3] 加载模型: {model_name}")
    model = ModelRegistry.create(model_name)
    dimension = model.get_model_info()["dimension"]
    device = model.device
    logger.info(f"模型维度: {dimension}, 设备: {device}")

    # 编码测试集和验证集
    logger.info(f"  编码测试集 ({len(test_texts):,} 条)...")
    t0 = time.time()
    test_embeddings_d = model.encode(test_texts, batch_size=64, show_progress=True, use_cache=True)
    logger.info(f"  测试集编码耗时: {time.time() - t0:.1f}s")

    logger.info(f"  编码验证集 ({len(val_texts):,} 条)...")
    t0 = time.time()
    val_embeddings_d = model.encode(val_texts, batch_size=64, show_progress=True, use_cache=True)
    logger.info(f"  验证集编码耗时: {time.time() - t0:.1f}s")

    # Dmeta: V8最优配置是 cluster_s60 + validation tp=0.5
    # 但V9确认随机种子3000也有效，这里测试随机种子扩展
    dmeta_results = []

    for seed_size in [3000, 4000, 5000, 6000]:
        logger.info(f"\n--- Dmeta 种子数: {seed_size} ---")
        seed_df = select_seed_samples(train_df, seed_size, random_state=42)

        for config in [
            {"threshold_method": "corpus", "target_precision": 0.35, "vote_k": 15, "search_k": 300},
            {"threshold_method": "validation", "target_precision": 0.50, "vote_k": 15},
        ]:
            threshold_method = config["threshold_method"]
            target_prec = config["target_precision"]
            vote_k = config["vote_k"]
            search_k = config.get("search_k", 300)

            strategy = f"random_s{seed_size}_{threshold_method}_tp{target_prec}_vk{vote_k}"
            logger.info(f"\n策略: {strategy}")

            try:
                result = build_and_evaluate(
                    model=model, train_df=train_df, seed_df=seed_df,
                    test_embeddings=test_embeddings_d, test_labels=test_labels_arr,
                    target_precision=target_prec, search_k=search_k, vote_k=vote_k,
                    threshold_method=threshold_method,
                    val_embeddings=val_embeddings_d if threshold_method == "validation" else None,
                    val_labels=val_labels_arr if threshold_method == "validation" else None,
                )

                v = result['vote']
                ts = result['threshold_stats']
                per_label = evaluate_per_label(result['predictions'], test_labels_arr, n_labels)

                dmeta_results.append({
                    "strategy": strategy,
                    "seed_size": seed_size,
                    "threshold_method": threshold_method,
                    "target_precision": target_prec,
                    "vote_k": vote_k,
                    "vote": v,
                    "threshold_stats": ts,
                    "per_label": {str(k): v for k, v in per_label.items()},
                    "timing": result['timing'],
                })

                logger.info(
                    f"  覆盖率={v['coverage']:.4f}, 准确率={v['accuracy']:.4f}, "
                    f"F1={v['f1']:.4f}, 阈值均值={ts['mean']:.4f}"
                )
            except Exception as e:
                logger.error(f"  策略 {strategy} 失败: {e}")
                import traceback
                traceback.print_exc()

    all_results["dmeta_seed_expansion"] = {
        "model": model_name,
        "dimension": dimension,
        "device": device,
        "test_set_size": len(test_texts),
        "results": dmeta_results,
    }

    # 释放Dmeta模型
    del model
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    # ============================================================
    # 4. 保存结果
    # ============================================================
    output_path = Path("experiments/v10_seed_expansion")
    output_path.mkdir(parents=True, exist_ok=True)
    with open(output_path / "results.json", 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)

    # ============================================================
    # 5. 汇总
    # ============================================================
    logger.success("\n" + "=" * 100)
    logger.success("V10 实验结果汇总")
    logger.success("=" * 100)

    # GTE 汇总
    logger.success("\n--- GTE-base-zh 种子扩展实验 ---")
    logger.success(f"{'策略':<55} {'种子数':>6} {'cov':>6} {'acc':>6} {'F1':>7} {'ΔF1_vs_3000':>12}")
    logger.success("-" * 100)

    # 找到3000种子基线F1
    baseline_f1 = None
    for r in gte_results:
        if r["seed_size"] == 3000 and r["threshold_method"] == "corpus" and r["target_precision"] == 0.35:
            baseline_f1 = r["vote"]["f1"]
            break
    if baseline_f1 is None:
        # fallback: use first 3000 result
        for r in gte_results:
            if r["seed_size"] == 3000:
                baseline_f1 = r["vote"]["f1"]
                break

    for r in gte_results:
        v = r['vote']
        delta = v['f1'] - baseline_f1 if baseline_f1 else 0
        logger.success(
            f"{r['strategy']:<55} {r['seed_size']:>6} "
            f"{v['coverage']:>6.4f} {v['accuracy']:>6.4f} {v['f1']:>7.4f} {delta:>+12.4f}"
        )

    # Dmeta 汇总
    logger.success("\n--- Dmeta-embedding-zh-small 种子扩展实验 ---")
    logger.success(f"{'策略':<55} {'种子数':>6} {'cov':>6} {'acc':>6} {'F1':>7} {'ΔF1_vs_3000':>12}")
    logger.success("-" * 100)

    dmeta_baseline_f1 = None
    for r in dmeta_results:
        if r["seed_size"] == 3000 and r["threshold_method"] == "corpus" and r["target_precision"] == 0.35:
            dmeta_baseline_f1 = r["vote"]["f1"]
            break
    if dmeta_baseline_f1 is None:
        for r in dmeta_results:
            if r["seed_size"] == 3000:
                dmeta_baseline_f1 = r["vote"]["f1"]
                break

    for r in dmeta_results:
        v = r['vote']
        delta = v['f1'] - dmeta_baseline_f1 if dmeta_baseline_f1 else 0
        logger.success(
            f"{r['strategy']:<55} {r['seed_size']:>6} "
            f"{v['coverage']:>6.4f} {v['accuracy']:>6.4f} {v['f1']:>7.4f} {delta:>+12.4f}"
        )

    # 找到各模型最优结果
    best_gte = max(gte_results, key=lambda x: x['vote']['f1'])
    best_dmeta = max(dmeta_results, key=lambda x: x['vote']['f1'])

    logger.success(f"\nGTE最优: {best_gte['strategy']}, F1={best_gte['vote']['f1']:.4f}")
    logger.success(f"Dmeta最优: {best_dmeta['strategy']}, F1={best_dmeta['vote']['f1']:.4f}")
    logger.success(f"\nV9基线 (GTE 3000种子): F1=0.7007")
    logger.success(f"V10最优 (GTE {best_gte['seed_size']}种子): F1={best_gte['vote']['f1']:.4f}")
    logger.success(f"增益: {best_gte['vote']['f1'] - 0.7007:+.4f}")

    logger.success(f"\n结果已保存到: {output_path / 'results.json'}")
    return all_results


if __name__ == "__main__":
    main()
