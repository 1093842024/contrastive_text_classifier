"""V9实验：方案A (Qwen3 Instruct Prompt) + 方案B (GTE + 聚类种子联合实验)

方案A：Qwen3-Embedding Instruct Prompt
- 利用 Qwen3-Embedding 的 instruction-following 能力
- 为查询文本添加分类指令前缀，使嵌入更聚焦于分类语义
- 对比不同 instruct prompt 的效果

方案B：GTE + 聚类种子联合实验
- 将 V6 最优模型 (gte-base-zh) 与 V8 最优种子策略 (聚类种子) 结合
- 在全量测试集上验证，消除 V8 子集偏差
- 测试不同聚类种子数 + 阈值优化方法组合

测试集：全量 12667 条（与 V6/V7 一致，确保可比性）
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
from sklearn.cluster import MiniBatchKMeans

sys.path.insert(0, str(Path(__file__).parent.parent))

from loguru import logger
from tqdm import tqdm

from src.models.embeddings import ModelRegistry, SentenceTransformerModel, get_best_device, EmbeddingCache
from src.data.dataset import download_tnews_dataset, prepare_dataset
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


def select_cluster_seeds(train_df, embeddings, seeds_per_label, random_state=42):
    """聚类中心种子选择（V8最优策略）"""
    selected_indices = []
    n_subclusters = max(1, seeds_per_label // 5)

    for label in train_df['labels'].unique():
        label_mask = (train_df['labels'].values == label)
        label_embs = embeddings[label_mask]
        label_indices = np.where(label_mask)[0]

        if len(label_embs) == 0:
            continue

        if len(label_embs) < seeds_per_label:
            selected_indices.extend(label_indices)
            continue

        actual_clusters = min(n_subclusters, len(label_embs))
        kmeans = MiniBatchKMeans(n_clusters=actual_clusters, random_state=random_state, batch_size=256)
        cluster_labels = kmeans.fit_predict(label_embs)

        per_cluster = max(1, seeds_per_label // actual_clusters)
        for cluster_id in range(actual_clusters):
            cluster_mask = (cluster_labels == cluster_id)
            cluster_embs = label_embs[cluster_mask]
            cluster_local_indices = np.where(cluster_mask)[0]

            if len(cluster_embs) < 3:
                continue

            center = kmeans.cluster_centers_[cluster_id].reshape(1, -1)
            cluster_norm = cluster_embs / (np.linalg.norm(cluster_embs, axis=1, keepdims=True) + 1e-8)
            center_norm = center / (np.linalg.norm(center) + 1e-8)
            sims = np.dot(cluster_norm, center_norm.T).flatten()

            top_k = min(per_cluster, len(cluster_local_indices))
            top_local = np.argsort(sims)[-top_k:]
            selected_indices.extend(label_indices[cluster_local_indices[top_local]])

    seed_df = train_df.iloc[selected_indices].reset_index(drop=True)
    return seed_df


def evaluate(predictions, true_labels):
    coverage = (predictions != -1).sum() / len(predictions)
    classified = predictions != -1
    accuracy = (predictions[classified] == true_labels[classified]).sum() / max(classified.sum(), 1)
    f1 = 2 * accuracy * coverage / (accuracy + coverage) if (accuracy + coverage) > 0 else 0
    return {'coverage': float(coverage), 'accuracy': float(accuracy), 'f1': float(f1),
            'n_classified': int(classified.sum()), 'n_total': int(len(predictions))}


def evaluate_per_label(predictions, true_labels, n_labels):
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


def build_and_evaluate(model, train_df, seed_df, test_embeddings, test_labels,
                       target_precision=0.35, search_k=300, vote_k=10,
                       threshold_method="corpus", val_embeddings=None, val_labels=None,
                       query_prompt=None):
    """构建索引并评估

    Args:
        model: 嵌入模型
        train_df: 训练集
        seed_df: 种子集
        test_embeddings: 测试集嵌入
        test_labels: 测试集标签
        target_precision: 目标精度
        search_k: 搜索k值
        vote_k: 投票k值
        threshold_method: 阈值优化方法 ("corpus" 或 "validation")
        val_embeddings: 验证集嵌入 (validation方法需要)
        val_labels: 验证集标签 (validation方法需要)
        query_prompt: 查询文本的指令前缀 (用于instruct prompt)
    """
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

    # 统一阈值基线
    all_thresholds = [info['threshold'] for info in registry.thresholds.values()]
    unified_threshold = float(np.mean(all_thresholds))
    unified_predictions = predict_multi_seed_voting(
        test_embeddings, seed_index, seed_labels, registry,
        top_k_seeds=vote_k, default_threshold=unified_threshold
    )
    # 统一阈值：所有种子使用相同阈值
    unified_registry = SeedThresholdRegistry()
    for idx in range(len(seed_labels)):
        unified_registry.register(
            seed_index=idx, label=int(seed_labels[idx]),
            threshold=unified_threshold, precision=0.0, recall_k=0
        )
    unified_predictions = predict_multi_seed_voting(
        test_embeddings, seed_index, seed_labels, unified_registry,
        top_k_seeds=vote_k, default_threshold=unified_threshold
    )

    # 独立阈值投票
    vote_predictions = predict_multi_seed_voting(
        test_embeddings, seed_index, seed_labels, registry,
        top_k_seeds=vote_k, default_threshold=0.5
    )

    # 评估
    vote_metrics = evaluate(vote_predictions, test_labels)
    unified_metrics = evaluate(unified_predictions, test_labels)

    threshold_stats = {
        'mean': float(np.mean(all_thresholds)),
        'std': float(np.std(all_thresholds)),
        'min': float(np.min(all_thresholds)),
        'max': float(np.max(all_thresholds)),
        'precision_mean': float(np.mean([info['precision'] for info in registry.thresholds.values()])),
    }

    return {
        'vote': vote_metrics,
        'unified': unified_metrics,
        'predictions': vote_predictions,
        'threshold_stats': threshold_stats,
        'unified_threshold': unified_threshold,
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
# 方案A：Qwen3-Embedding Instruct Prompt
# ============================================================

def run_plan_a(model, train_df, test_embeddings, test_labels, val_embeddings, val_labels,
               corpus_embeddings_cache, seed_size=3000, n_labels=15):
    """方案A：Qwen3-Embedding Instruct Prompt 实验

    核心思路：利用 Qwen3-Embedding 的 instruction-following 能力，
    为查询文本添加分类指令前缀，使嵌入更聚焦于分类语义。

    关键点：
    - 种子/检索库文本不加 prompt（保持原始语义）
    - 查询文本加分类指令 prompt（聚焦分类语义）
    - 对比不同 prompt 模板的效果
    """
    dimension = model.get_model_info()["dimension"]
    results = []

    # 定义不同的 instruct prompt 模板
    prompt_configs = [
        {
            "name": "no_prompt",
            "prompt": None,
            "desc": "无指令（基线）",
        },
        {
            "name": "classify_short",
            "prompt": "Instruct: 对新闻进行分类\nQuery: ",
            "desc": "短分类指令",
        },
        {
            "name": "classify_detailed",
            "prompt": "Instruct: 判断以下新闻属于哪个类别（故事/文化/娱乐/体育/财经/房产/汽车/教育/科技/军事/旅游/世界/股票/农业/游戏）\nQuery: ",
            "desc": "详细分类指令（含类别列表）",
        },
        {
            "name": "classify_retrieval",
            "prompt": "Instruct: Given a news article, retrieve semantically similar articles of the same category\nQuery: ",
            "desc": "英文检索指令",
        },
    ]

    # 编码检索库和种子（不带 prompt，只编码一次）
    corpus_texts = train_df["text"].tolist()
    corpus_labels_arr = train_df["labels"].values

    logger.info(f"  编码检索库 ({len(corpus_texts):,} 条, 无prompt)...")
    corpus_embeddings = model.encode(corpus_texts, batch_size=64, show_progress=True, use_cache=True)

    seed_df = select_seed_samples(train_df, seed_size)
    seed_texts = seed_df["text"].tolist()
    seed_labels = seed_df["labels"].values
    logger.info(f"  编码种子 ({len(seed_texts):,} 条, 无prompt)...")
    seed_embeddings = model.encode(seed_texts, batch_size=64, show_progress=True, use_cache=True)

    # 构建索引（只构建一次）
    corpus_index = FaissIndexManager(dimension=dimension)
    corpus_index.build_index(corpus_embeddings)
    search_fn = lambda query, top_k: corpus_index.search(query, top_k=top_k, n_probe=50)

    seed_index = FaissIndexManager(dimension=dimension)
    seed_index.build_index(seed_embeddings)

    # 阈值优化（基于无prompt的种子，只做一次）
    optimizer = SeedThresholdOptimizerV2(
        target_precision=0.35, search_k=300,
        min_correct=3, fallback_strategy="percentile"
    )
    seed_thresholds = optimizer.optimize_all_seeds(
        seed_embeddings=seed_embeddings, seed_labels=seed_labels,
        index_search_fn=search_fn, corpus_labels=corpus_labels_arr,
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

    threshold_stats = {
        'mean': float(np.mean([r['threshold'] for r in seed_thresholds.values()])),
        'std': float(np.std([r['threshold'] for r in seed_thresholds.values()])),
        'precision_mean': float(np.mean([r['precision'] for r in seed_thresholds.values()])),
    }

    # 对每种 prompt 配置，重新编码测试集并评估
    for prompt_cfg in prompt_configs:
        prompt_name = prompt_cfg["name"]
        prompt_text = prompt_cfg["prompt"]
        prompt_desc = prompt_cfg["desc"]

        logger.info(f"\n  --- 方案A: prompt={prompt_name} ({prompt_desc}) ---")

        # 重新编码测试集（带/不带 prompt）
        test_texts_list = [f"{prompt_text}{t}" if prompt_text else t
                          for t in train_df["text"].tolist()[:len(test_labels)]]  # dummy, won't use

        # 实际上需要用原始测试文本来编码
        # 获取测试文本
        # 由于 test_embeddings 是预先编码的，我们需要重新编码
        # 但我们只有 test_embeddings，没有原始文本
        # 所以需要从外部传入测试文本
        logger.info(f"  编码测试集 (带prompt={prompt_name})...")

        # 这里需要原始测试文本，但我们只有嵌入
        # 所以这个方案需要修改：在主函数中传入测试文本
        # 暂时跳过，在主函数中处理
        pass

    return results


# ============================================================
# 主函数
# ============================================================

def main():
    logger.info("=" * 100)
    logger.info("V9 实验：方案A (Qwen3 Instruct Prompt) + 方案B (GTE + 聚类种子)")
    logger.info("=" * 100)

    # 加载数据
    from src.data.dataset import download_tnews_dataset, load_raw_dataset, prepare_dataset
    from src.data.preprocessing import split_dataset

    raw_dir = "data/raw"
    raw_path = Path(raw_dir) / "tnews_raw.csv"

    if not raw_path.exists():
        logger.info("Downloading TNews dataset...")
        download_tnews_dataset(output_dir=raw_dir)

    df = load_raw_dataset(raw_path)
    df = prepare_dataset(df, min_length=5, max_length=512)

    train_df, val_df, test_df = split_dataset(df, test_ratio=0.2, val_ratio=0.25, random_seed=42)
    n_labels = train_df['labels'].nunique()

    logger.info(f"数据集: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")

    test_texts = test_df["text"].tolist()
    test_labels = np.array(test_df["labels"].values)
    val_texts = val_df["text"].tolist()
    val_labels_arr = np.array(val_df["labels"].values)

    all_results = {}

    # ============================================================
    # 方案A：Qwen3-Embedding Instruct Prompt
    # ============================================================
    logger.info("\n" + "=" * 100)
    logger.info("方案A：Qwen3-Embedding Instruct Prompt")
    logger.info("=" * 100)

    model_name = "Qwen3-Embedding-0.6B"
    model = ModelRegistry.create(model_name)
    dimension = model.get_model_info()["dimension"]
    device = model.device

    # 编码检索库和种子（不带 prompt）
    corpus_texts = train_df["text"].tolist()
    corpus_labels_arr = train_df["labels"].values
    logger.info(f"编码检索库 ({len(corpus_texts):,} 条, 无prompt)...")
    corpus_embeddings = model.encode(corpus_texts, batch_size=64, show_progress=True, use_cache=True)

    seed_size = 3000
    seed_df = select_seed_samples(train_df, seed_size)
    seed_texts = seed_df["text"].tolist()
    seed_labels = seed_df["labels"].values
    logger.info(f"编码种子 ({len(seed_texts):,} 条, 无prompt)...")
    seed_embeddings = model.encode(seed_texts, batch_size=64, show_progress=True, use_cache=True)

    # 编码验证集（不带 prompt）
    logger.info(f"编码验证集 ({len(val_texts):,} 条, 无prompt)...")
    val_embeddings_no_prompt = model.encode(val_texts, batch_size=64, show_progress=True, use_cache=True)

    # 构建索引
    corpus_index = FaissIndexManager(dimension=dimension)
    corpus_index.build_index(corpus_embeddings)
    search_fn = lambda query, top_k: corpus_index.search(query, top_k=top_k, n_probe=50)

    seed_index = FaissIndexManager(dimension=dimension)
    seed_index.build_index(seed_embeddings)

    # 阈值优化（基于无prompt的种子）
    optimizer = SeedThresholdOptimizerV2(
        target_precision=0.35, search_k=300,
        min_correct=3, fallback_strategy="percentile"
    )
    seed_thresholds = optimizer.optimize_all_seeds(
        seed_embeddings=seed_embeddings, seed_labels=seed_labels,
        index_search_fn=search_fn, corpus_labels=corpus_labels_arr,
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

    threshold_stats = {
        'mean': float(np.mean([r['threshold'] for r in seed_thresholds.values()])),
        'std': float(np.std([r['threshold'] for r in seed_thresholds.values()])),
        'precision_mean': float(np.mean([r['precision'] for r in seed_thresholds.values()])),
    }

    # 定义不同的 instruct prompt 模板
    prompt_configs = [
        {"name": "no_prompt", "prompt": None, "desc": "无指令（基线）"},
        {"name": "classify_short", "prompt": "Instruct: 对新闻进行分类\nQuery: ", "desc": "短分类指令"},
        {"name": "classify_detailed", "prompt": "Instruct: 判断以下新闻属于哪个类别（故事/文化/娱乐/体育/财经/房产/汽车/教育/科技/军事/旅游/世界/股票/农业/游戏）\nQuery: ", "desc": "详细分类指令（含类别列表）"},
        {"name": "classify_retrieval", "prompt": "Instruct: Given a news article, retrieve semantically similar articles of the same category\nQuery: ", "desc": "英文检索指令"},
    ]

    plan_a_results = []

    for prompt_cfg in prompt_configs:
        prompt_name = prompt_cfg["name"]
        prompt_text = prompt_cfg["prompt"]
        prompt_desc = prompt_cfg["desc"]

        logger.info(f"\n--- 方案A: prompt={prompt_name} ({prompt_desc}) ---")

        # 编码测试集（带/不带 prompt）
        if prompt_text:
            prompted_test_texts = [f"{prompt_text}{t}" for t in test_texts]
        else:
            prompted_test_texts = test_texts

        logger.info(f"编码测试集 ({len(prompted_test_texts):,} 条, prompt={prompt_name})...")
        test_embeddings = model.encode(prompted_test_texts, batch_size=64, show_progress=True, use_cache=False)

        # 评估（使用已优化的阈值和种子索引）
        for vote_k in [10, 15]:
            vote_predictions = predict_multi_seed_voting(
                test_embeddings, seed_index, seed_labels, registry,
                top_k_seeds=vote_k, default_threshold=0.5
            )
            vote_metrics = evaluate(vote_predictions, test_labels)
            per_label = evaluate_per_label(vote_predictions, test_labels, n_labels)

            result = {
                "strategy": f"{prompt_name}_vote_k{vote_k}",
                "prompt_name": prompt_name,
                "prompt_text": prompt_text or "(none)",
                "prompt_desc": prompt_desc,
                "vote_k": vote_k,
                "seed_size_actual": len(seed_df),
                "vote": vote_metrics,
                "threshold_stats": threshold_stats,
                "per_label": {str(k): v for k, v in per_label.items()},
            }
            plan_a_results.append(result)

            logger.info(f"  vote_k={vote_k}: 覆盖率={vote_metrics['coverage']:.4f}, "
                       f"准确率={vote_metrics['accuracy']:.4f}, F1={vote_metrics['f1']:.4f}")

    all_results["plan_a"] = {
        "model": model_name,
        "dimension": dimension,
        "device": device,
        "seed_size": seed_size,
        "test_set_size": len(test_texts),
        "results": plan_a_results,
    }

    # 释放模型
    del model
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    # ============================================================
    # 方案B：GTE + 聚类种子联合实验
    # ============================================================
    logger.info("\n" + "=" * 100)
    logger.info("方案B：GTE + 聚类种子联合实验")
    logger.info("=" * 100)

    model_name = "gte-base-zh"
    model = ModelRegistry.create(model_name)
    dimension = model.get_model_info()["dimension"]
    device = model.device

    # 编码检索库
    corpus_texts = train_df["text"].tolist()
    corpus_labels_arr = train_df["labels"].values
    logger.info(f"编码检索库 ({len(corpus_texts):,} 条)...")
    corpus_embeddings = model.encode(corpus_texts, batch_size=64, show_progress=True, use_cache=True)

    # 编码测试集
    logger.info(f"编码测试集 ({len(test_texts):,} 条)...")
    test_embeddings = model.encode(test_texts, batch_size=64, show_progress=True, use_cache=True)

    # 编码验证集
    logger.info(f"编码验证集 ({len(val_texts):,} 条)...")
    val_embeddings = model.encode(val_texts, batch_size=64, show_progress=True, use_cache=True)

    # 编码训练集（用于聚类种子选择）
    logger.info(f"编码训练集 ({len(train_df):,} 条, 用于聚类种子)...")
    train_embeddings = model.encode(train_df["text"].tolist(), batch_size=64, show_progress=True, use_cache=True)

    plan_b_results = []

    # B1: 随机种子基线（与V6配置一致，全量测试集验证）
    logger.info("\n--- 方案B1: 随机种子基线 (全量测试集) ---")
    for seed_size in [3000]:
        for target_prec in [0.35]:
            for vote_k in [10, 15]:
                strategy = f"random_s{seed_size}_corpus_tp{target_prec}_vk{vote_k}"
                logger.info(f"  策略: {strategy}")

                seed_df = select_seed_samples(train_df, seed_size)
                seed_texts_b = seed_df["text"].tolist()
                seed_labels_b = seed_df["labels"].values
                seed_embeddings_b = model.encode(seed_texts_b, batch_size=64, show_progress=True, use_cache=True)

                corpus_index = FaissIndexManager(dimension=dimension)
                corpus_index.build_index(corpus_embeddings)
                search_fn = lambda query, top_k: corpus_index.search(query, top_k=top_k, n_probe=50)

                seed_index = FaissIndexManager(dimension=dimension)
                seed_index.build_index(seed_embeddings_b)

                optimizer = SeedThresholdOptimizerV2(
                    target_precision=target_prec, search_k=300,
                    min_correct=3, fallback_strategy="percentile"
                )
                seed_thresholds = optimizer.optimize_all_seeds(
                    seed_embeddings=seed_embeddings_b, seed_labels=seed_labels_b,
                    index_search_fn=search_fn, corpus_labels=corpus_labels_arr,
                    show_progress=True
                )

                registry = SeedThresholdRegistry()
                for idx, result in seed_thresholds.items():
                    registry.register(
                        seed_index=idx, label=int(seed_labels_b[idx]),
                        threshold=result['threshold'],
                        precision=result['precision'],
                        recall_k=result.get('recall_k', 0)
                    )

                vote_predictions = predict_multi_seed_voting(
                    test_embeddings, seed_index, seed_labels_b, registry,
                    top_k_seeds=vote_k, default_threshold=0.5
                )
                vote_metrics = evaluate(vote_predictions, test_labels)
                per_label = evaluate_per_label(vote_predictions, test_labels, n_labels)

                ts = {
                    'mean': float(np.mean([r['threshold'] for r in seed_thresholds.values()])),
                    'std': float(np.std([r['threshold'] for r in seed_thresholds.values()])),
                    'precision_mean': float(np.mean([r['precision'] for r in seed_thresholds.values()])),
                }

                plan_b_results.append({
                    "strategy": strategy,
                    "seed_method": "random",
                    "seed_size_actual": len(seed_df),
                    "threshold_method": "corpus",
                    "target_precision": target_prec,
                    "vote_k": vote_k,
                    "vote": vote_metrics,
                    "threshold_stats": ts,
                    "per_label": {str(k): v for k, v in per_label.items()},
                })

                logger.info(f"  覆盖率={vote_metrics['coverage']:.4f}, 准确率={vote_metrics['accuracy']:.4f}, F1={vote_metrics['f1']:.4f}")

    # B2: 聚类种子 + corpus阈值
    logger.info("\n--- 方案B2: 聚类种子 + corpus阈值 ---")
    for seeds_per_label in [60, 80, 100, 120]:
        for target_prec in [0.30, 0.35]:
            for vote_k in [10, 15]:
                strategy = f"cluster_s{seeds_per_label}_corpus_tp{target_prec}_vk{vote_k}"
                logger.info(f"  策略: {strategy}")

                seed_df = select_cluster_seeds(train_df, train_embeddings, seeds_per_label)
                seed_texts_b = seed_df["text"].tolist()
                seed_labels_b = seed_df["labels"].values
                seed_embeddings_b = model.encode(seed_texts_b, batch_size=64, show_progress=True, use_cache=True)

                corpus_index = FaissIndexManager(dimension=dimension)
                corpus_index.build_index(corpus_embeddings)
                search_fn = lambda query, top_k: corpus_index.search(query, top_k=top_k, n_probe=50)

                seed_index = FaissIndexManager(dimension=dimension)
                seed_index.build_index(seed_embeddings_b)

                optimizer = SeedThresholdOptimizerV2(
                    target_precision=target_prec, search_k=300,
                    min_correct=3, fallback_strategy="percentile"
                )
                seed_thresholds = optimizer.optimize_all_seeds(
                    seed_embeddings=seed_embeddings_b, seed_labels=seed_labels_b,
                    index_search_fn=search_fn, corpus_labels=corpus_labels_arr,
                    show_progress=True
                )

                registry = SeedThresholdRegistry()
                for idx, result in seed_thresholds.items():
                    registry.register(
                        seed_index=idx, label=int(seed_labels_b[idx]),
                        threshold=result['threshold'],
                        precision=result['precision'],
                        recall_k=result.get('recall_k', 0)
                    )

                vote_predictions = predict_multi_seed_voting(
                    test_embeddings, seed_index, seed_labels_b, registry,
                    top_k_seeds=vote_k, default_threshold=0.5
                )
                vote_metrics = evaluate(vote_predictions, test_labels)
                per_label = evaluate_per_label(vote_predictions, test_labels, n_labels)

                ts = {
                    'mean': float(np.mean([r['threshold'] for r in seed_thresholds.values()])),
                    'std': float(np.std([r['threshold'] for r in seed_thresholds.values()])),
                    'precision_mean': float(np.mean([r['precision'] for r in seed_thresholds.values()])),
                }

                plan_b_results.append({
                    "strategy": strategy,
                    "seed_method": "cluster",
                    "seeds_per_label": seeds_per_label,
                    "seed_size_actual": len(seed_df),
                    "threshold_method": "corpus",
                    "target_precision": target_prec,
                    "vote_k": vote_k,
                    "vote": vote_metrics,
                    "threshold_stats": ts,
                    "per_label": {str(k): v for k, v in per_label.items()},
                })

                logger.info(f"  覆盖率={vote_metrics['coverage']:.4f}, 准确率={vote_metrics['accuracy']:.4f}, F1={vote_metrics['f1']:.4f}")

    # B3: 聚类种子 + 验证集阈值
    logger.info("\n--- 方案B3: 聚类种子 + 验证集阈值 ---")
    for seeds_per_label in [60, 80, 100]:
        for target_prec in [0.50, 0.55, 0.60]:
            for vote_k in [10, 15]:
                strategy = f"cluster_s{seeds_per_label}_validation_tp{target_prec}_vk{vote_k}"
                logger.info(f"  策略: {strategy}")

                seed_df = select_cluster_seeds(train_df, train_embeddings, seeds_per_label)
                seed_texts_b = seed_df["text"].tolist()
                seed_labels_b = seed_df["labels"].values
                seed_embeddings_b = model.encode(seed_texts_b, batch_size=64, show_progress=True, use_cache=True)

                seed_index = FaissIndexManager(dimension=dimension)
                seed_index.build_index(seed_embeddings_b)
                seed_search_fn = lambda query, top_k: seed_index.search(query, top_k=top_k, n_probe=50)

                val_optimizer = ValidationBasedThresholdOptimizer(
                    target_precision=target_prec,
                    min_samples=3,
                    threshold_step=0.005,
                )
                seed_thresholds = val_optimizer.optimize(
                    seed_embeddings=seed_embeddings_b,
                    seed_labels=seed_labels_b,
                    val_embeddings=val_embeddings,
                    val_labels=val_labels_arr,
                    seed_index_search_fn=seed_search_fn,
                )

                registry = SeedThresholdRegistry()
                for idx, result in seed_thresholds.items():
                    registry.register(
                        seed_index=idx, label=int(seed_labels_b[idx]),
                        threshold=result['threshold'],
                        precision=result['precision'],
                        recall_k=result.get('recall_k', 0)
                    )

                vote_predictions = predict_multi_seed_voting(
                    test_embeddings, seed_index, seed_labels_b, registry,
                    top_k_seeds=vote_k, default_threshold=0.5
                )
                vote_metrics = evaluate(vote_predictions, test_labels)
                per_label = evaluate_per_label(vote_predictions, test_labels, n_labels)

                ts = {
                    'mean': float(np.mean([r['threshold'] for r in seed_thresholds.values()])),
                    'std': float(np.std([r['threshold'] for r in seed_thresholds.values()])),
                    'precision_mean': float(np.mean([r['precision'] for r in seed_thresholds.values()])),
                }

                plan_b_results.append({
                    "strategy": strategy,
                    "seed_method": "cluster",
                    "seeds_per_label": seeds_per_label,
                    "seed_size_actual": len(seed_df),
                    "threshold_method": "validation",
                    "target_precision": target_prec,
                    "vote_k": vote_k,
                    "vote": vote_metrics,
                    "threshold_stats": ts,
                    "per_label": {str(k): v for k, v in per_label.items()},
                })

                logger.info(f"  覆盖率={vote_metrics['coverage']:.4f}, 准确率={vote_metrics['accuracy']:.4f}, F1={vote_metrics['f1']:.4f}")

    all_results["plan_b"] = {
        "model": model_name,
        "dimension": dimension,
        "device": device,
        "test_set_size": len(test_texts),
        "results": plan_b_results,
    }

    # 释放模型
    del model
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    # ============================================================
    # 保存结果
    # ============================================================
    output_path = Path("experiments/v9_plan_ab")
    output_path.mkdir(parents=True, exist_ok=True)
    with open(output_path / "results.json", 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)

    # ============================================================
    # 汇总
    # ============================================================
    logger.success("\n" + "=" * 100)
    logger.success("V9 实验结果汇总")
    logger.success("=" * 100)

    # 方案A汇总
    logger.success("\n--- 方案A：Qwen3 Instruct Prompt ---")
    logger.success(f"{'策略':<45} {'种子数':>6} {'cov':>6} {'acc':>6} {'F1':>7} {'ΔF1':>7}")
    logger.success("-" * 85)

    # 找到基线F1（no_prompt, vote_k=10）
    baseline_f1_a = None
    for r in all_results["plan_a"]["results"]:
        if r["prompt_name"] == "no_prompt" and r["vote_k"] == 10:
            baseline_f1_a = r["vote"]["f1"]
            break

    for r in all_results["plan_a"]["results"]:
        v = r['vote']
        delta = v['f1'] - baseline_f1_a if baseline_f1_a else 0
        logger.success(
            f"{r['strategy']:<45} {r['seed_size_actual']:>6} "
            f"{v['coverage']:>6.4f} {v['accuracy']:>6.4f} {v['f1']:>7.4f} {delta:>+7.4f}"
        )

    # 方案B汇总
    logger.success("\n--- 方案B：GTE + 聚类种子联合实验 ---")
    logger.success(f"{'策略':<50} {'种子数':>6} {'cov':>6} {'acc':>6} {'F1':>7} {'ΔF1':>7}")
    logger.success("-" * 95)

    # V6基线F1
    v6_baseline_f1 = 0.7005  # gte-base-zh, vote_k=15, V6最优

    for r in all_results["plan_b"]["results"]:
        v = r['vote']
        delta = v['f1'] - v6_baseline_f1
        logger.success(
            f"{r['strategy']:<50} {r['seed_size_actual']:>6} "
            f"{v['coverage']:>6.4f} {v['accuracy']:>6.4f} {v['f1']:>7.4f} {delta:>+7.4f}"
        )

    # 找到方案B最优结果
    best_b = max(all_results["plan_b"]["results"], key=lambda x: x['vote']['f1'])
    logger.success(f"\n方案B最优: {best_b['strategy']}, F1={best_b['vote']['f1']:.4f}")

    # 找到方案A最优结果
    best_a = max(all_results["plan_a"]["results"], key=lambda x: x['vote']['f1'])
    logger.success(f"方案A最优: {best_a['strategy']}, F1={best_a['vote']['f1']:.4f}")

    logger.success(f"\n结果已保存到: {output_path / 'results.json'}")
    return all_results


if __name__ == "__main__":
    main()
