"""V5优化实验：P1种子质量筛选 + P2更大嵌入模型 + P4自适应投票 + P5增量种子补充 + P6全量验证"""

from pathlib import Path
import numpy as np
import pandas as pd
import json
import sys
import time
from collections import Counter, defaultdict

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
    """每个类别的覆盖率"""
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


def build_pipeline(model, train_df, seed_df, test_embeddings, test_labels,
                   target_precision=0.40, search_k=300, vote_k=10):
    """构建完整pipeline并评估"""
    dimension = model.get_model_info()["dimension"]

    # 编码
    corpus_texts = train_df["text"].tolist()
    corpus_labels = train_df["labels"].values
    corpus_embeddings = model.encode(corpus_texts, batch_size=64, show_progress=False)

    seed_texts = seed_df["text"].tolist()
    seed_labels = seed_df["labels"].values
    seed_embeddings = model.encode(seed_texts, batch_size=64, show_progress=False)

    # 构建索引
    corpus_index = FaissIndexManager(dimension=dimension)
    corpus_index.build_index(corpus_embeddings)
    search_fn = lambda query, top_k: corpus_index.search(query, top_k=top_k, n_probe=50)

    seed_index = FaissIndexManager(dimension=dimension)
    seed_index.build_index(seed_embeddings)

    # 阈值优化
    optimizer = SeedThresholdOptimizerV2(
        target_precision=target_precision,
        search_k=search_k,
        min_correct=3,
        fallback_strategy="percentile"
    )
    seed_thresholds = optimizer.optimize_all_seeds(
        seed_embeddings=seed_embeddings, seed_labels=seed_labels,
        index_search_fn=search_fn, corpus_labels=corpus_labels,
        show_progress=False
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
        test_embeddings, seed_index, seed_labels, registry, top_k_seeds=vote_k)
    vote_metrics = evaluate(pred_vote, test_labels)

    return {
        'vote': vote_metrics,
        'threshold_stats': {
            'mean': stats['threshold_mean'],
            'std': stats['threshold_std'],
            'precision_mean': stats['precision_mean']
        },
        'seed_index': seed_index,
        'seed_labels': seed_labels,
        'registry': registry,
        'predictions': pred_vote
    }


# ============================================================
# 投票函数（含自适应机制）
# ============================================================

def predict_multi_seed_voting(test_embeddings, seed_index, seed_labels, registry,
                               top_k_seeds=10, default_threshold=0.5):
    """标准多种子投票"""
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


def predict_confidence_weighted(test_embeddings, seed_index, seed_labels, registry,
                                 top_k_seeds=10, default_threshold=0.5):
    """P4方案A：置信度加权投票 weight = sim * seed_precision"""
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
                seed_info = registry.get_seed_info(seed_idx)
                seed_prec = seed_info['precision'] if seed_info else 0.5
                label = int(seed_labels[seed_idx])
                votes[label] += sim * seed_prec
        predictions.append(votes.most_common(1)[0][0] if votes else -1)
    return np.array(predictions)


def predict_adaptive_vote_k(test_embeddings, seed_index, seed_labels, registry,
                             max_k=20, default_threshold=0.5):
    """P4方案B：自适应vote_k = max(5, int(n_pass_seeds * 0.8))"""
    predictions = []
    for i in range(len(test_embeddings)):
        test_emb = test_embeddings[i].reshape(1, -1).astype('float32')
        dists, indices = seed_index.search(test_emb, top_k=max_k, n_probe=50)
        # 先收集通过的种子
        passing = []
        for j in range(max_k):
            sim = float(dists[0, j])
            seed_idx = int(indices[0, j])
            threshold = registry.get_threshold(seed_idx) or default_threshold
            if sim >= threshold:
                passing.append((seed_idx, sim))

        n_pass = len(passing)
        adaptive_k = max(5, int(n_pass * 0.8))
        # 取前adaptive_k个通过的种子
        passing = passing[:adaptive_k]

        votes = Counter()
        for seed_idx, sim in passing:
            label = int(seed_labels[seed_idx])
            votes[label] += sim
        predictions.append(votes.most_common(1)[0][0] if votes else -1)
    return np.array(predictions)


def predict_threshold_relaxation(test_embeddings, seed_index, seed_labels, registry,
                                  top_k_seeds=10, default_threshold=0.5, relax_ratio=0.9):
    """P4方案C：阈值松弛投票 - sim > threshold*0.9 也参与投票（降权）"""
    predictions = []
    for i in range(len(test_embeddings)):
        test_emb = test_embeddings[i].reshape(1, -1).astype('float32')
        dists, indices = seed_index.search(test_emb, top_k=top_k_seeds, n_probe=50)
        votes = Counter()
        for j in range(top_k_seeds):
            sim = float(dists[0, j])
            seed_idx = int(indices[0, j])
            threshold = registry.get_threshold(seed_idx) or default_threshold
            relaxed_threshold = threshold * relax_ratio
            if sim >= threshold:
                # 完全通过
                label = int(seed_labels[seed_idx])
                votes[label] += sim
            elif sim >= relaxed_threshold:
                # 松弛通过，降权50%
                label = int(seed_labels[seed_idx])
                votes[label] += sim * 0.5
        predictions.append(votes.most_common(1)[0][0] if votes else -1)
    return np.array(predictions)


# ============================================================
# P1：种子质量筛选
# ============================================================

def select_centroid_seeds(train_df, corpus_embeddings, seed_size):
    """P1方案A：类中心种子 - 选择距质心最近的样本"""
    n_labels = train_df['labels'].nunique()
    samples_per_label = max(1, seed_size // n_labels)

    selected_indices = []
    for label in train_df['labels'].unique():
        label_mask = (train_df['labels'].values == label)
        label_embs = corpus_embeddings[label_mask]
        label_indices = np.where(label_mask)[0]

        if len(label_embs) == 0:
            continue

        # 计算质心
        centroid = label_embs.mean(axis=0, keepdims=True)
        # 计算到质心的距离
        sims = np.dot(label_embs, centroid.T).flatten()
        # 选最接近质心的
        top_k = min(samples_per_label, len(label_indices))
        top_local = np.argsort(sims)[-top_k:]
        selected_indices.extend(label_indices[top_local])

    return train_df.iloc[selected_indices].reset_index(drop=True)


def select_diversity_seeds(train_df, corpus_embeddings, seed_size, n_subclusters=5):
    """P1方案B：多样性种子 - 用k-means在类内聚类，从每个子簇中心选种子"""
    from sklearn.cluster import MiniBatchKMeans

    n_labels = train_df['labels'].nunique()
    samples_per_label = max(1, seed_size // n_labels)
    per_cluster = max(1, samples_per_label // n_subclusters)

    selected_indices = []
    for label in train_df['labels'].unique():
        label_mask = (train_df['labels'].values == label)
        label_embs = corpus_embeddings[label_mask]
        label_indices = np.where(label_mask)[0]

        if len(label_embs) < n_subclusters:
            # 太少，直接全选
            top_k = min(samples_per_label, len(label_indices))
            selected_indices.extend(label_indices[:top_k])
            continue

        actual_clusters = min(n_subclusters, len(label_embs))
        kmeans = MiniBatchKMeans(n_clusters=actual_clusters, random_state=42, batch_size=256)
        cluster_labels = kmeans.fit_predict(label_embs)

        for cluster_id in range(actual_clusters):
            cluster_mask = (cluster_labels == cluster_id)
            cluster_embs = label_embs[cluster_mask]
            cluster_local_indices = np.where(cluster_mask)[0]

            if len(cluster_embs) == 0:
                continue

            # 计算到簇中心的距离
            center = kmeans.cluster_centers_[cluster_id].reshape(1, -1)
            sims = np.dot(cluster_embs, center.T).flatten()
            top_k = min(per_cluster, len(cluster_local_indices))
            top_local = np.argsort(sims)[-top_k:]
            selected_indices.extend(label_indices[cluster_local_indices[top_local]])

    return train_df.iloc[selected_indices].reset_index(drop=True)


def select_boundary_seeds(train_df, corpus_embeddings, seed_size):
    """P1方案C：边界种子 - 选择距其他类质心最近的样本（类边界附近）"""
    n_labels = train_df['labels'].nunique()
    samples_per_label = max(1, seed_size // n_labels)

    # 先计算每个类的质心
    centroids = {}
    for label in train_df['labels'].unique():
        label_mask = (train_df['labels'].values == label)
        centroids[label] = corpus_embeddings[label_mask].mean(axis=0)

    selected_indices = []
    for label in train_df['labels'].unique():
        label_mask = (train_df['labels'].values == label)
        label_embs = corpus_embeddings[label_mask]
        label_indices = np.where(label_mask)[0]

        if len(label_embs) == 0:
            continue

        # 计算到最近其他类质心的相似度
        other_centroids = np.array([c for l, c in centroids.items() if l != label])
        # 与本类质心的距离
        own_sim = np.dot(label_embs, centroids[label].reshape(-1, 1)).flatten()
        # 与最近其他类质心的距离
        other_sims = np.dot(label_embs, other_centroids.T)
        max_other_sim = other_sims.max(axis=1)

        # 边界分数 = 与其他类的最大相似度 - 与本类的相似度
        # 越小（甚至为正）说明越接近边界
        boundary_score = max_other_sim - own_sim
        # 选边界分数最高的（最接近其他类的）
        top_k = min(samples_per_label, len(label_indices))
        top_local = np.argsort(boundary_score)[-top_k:]
        selected_indices.extend(label_indices[top_local])

    return train_df.iloc[selected_indices].reset_index(drop=True)


def run_p1(model, train_df, test_embeddings, test_labels, corpus_embeddings):
    """P1：种子质量筛选实验"""
    logger.info("=" * 80)
    logger.info("P1：种子质量筛选实验")
    logger.info("=" * 80)

    dimension = model.get_model_info()["dimension"]
    seed_size = 2000
    target_prec = 0.40
    search_k = 300
    vote_k = 10

    strategies = {
        "random": lambda: select_seed_samples(train_df, seed_size),
        "centroid": lambda: select_centroid_seeds(train_df, corpus_embeddings, seed_size),
        "diversity": lambda: select_diversity_seeds(train_df, corpus_embeddings, seed_size),
        "boundary": lambda: select_boundary_seeds(train_df, corpus_embeddings, seed_size),
    }

    results = []
    for name, fn in strategies.items():
        logger.info(f"\n--- P1: {name} 种子策略 ---")
        seed_df = fn()
        logger.info(f"  种子数={len(seed_df)}, 标签分布={dict(seed_df['labels'].value_counts().sort_index())}")

        result = build_pipeline(model, train_df, seed_df, test_embeddings, test_labels,
                                target_precision=target_prec, search_k=search_k, vote_k=vote_k)
        result['strategy'] = name
        result['seed_size_actual'] = len(seed_df)
        results.append(result)

        v = result['vote']
        logger.info(f"  覆盖率={v['coverage']:.4f}, 准确率={v['accuracy']:.4f}, F1={v['f1']:.4f}")

    return results


# ============================================================
# P2：更大嵌入模型
# ============================================================

def run_p2(train_df, test_texts, test_labels, n_test):
    """P2：更大嵌入模型实验"""
    logger.info("=" * 80)
    logger.info("P2：更大嵌入模型实验")
    logger.info("=" * 80)

    models_to_test = ["bge-small-zh", "bge-base-zh", "bge-large-zh"]
    seed_size = 3000
    target_prec = 0.35
    search_k = 300
    vote_k = 10

    results = []
    for model_name in models_to_test:
        logger.info(f"\n--- P2: {model_name} ---")
        try:
            model = ModelRegistry.create(model_name)
        except Exception as e:
            logger.warning(f"Failed to load {model_name}: {e}, skipping")
            continue

        dimension = model.get_model_info()["dimension"]
        logger.info(f"  维度={dimension}")

        # 编码
        corpus_texts = train_df["text"].tolist()
        corpus_labels = train_df["labels"].values
        logger.info(f"  编码检索库 ({len(corpus_texts):,} 条)...")
        corpus_embeddings = model.encode(corpus_texts, batch_size=64, show_progress=True)

        test_sample_size = min(n_test, len(test_texts))
        logger.info(f"  编码测试集 ({test_sample_size} 条)...")
        test_embeddings = model.encode(test_texts[:test_sample_size], batch_size=64, show_progress=True)
        test_labels_subset = test_labels[:test_sample_size]

        # 随机种子（基线）
        seed_df = select_seed_samples(train_df, seed_size)
        result = build_pipeline(model, train_df, seed_df, test_embeddings, test_labels_subset,
                                target_precision=target_prec, search_k=search_k, vote_k=vote_k)
        result['model_name'] = model_name
        result['dimension'] = dimension
        results.append(result)

        v = result['vote']
        logger.info(f"  覆盖率={v['coverage']:.4f}, 准确率={v['accuracy']:.4f}, F1={v['f1']:.4f}")

        # 释放模型内存
        del model
        import gc; gc.collect()

    return results


# ============================================================
# P4：自适应投票机制
# ============================================================

def run_p4(model, train_df, test_embeddings, test_labels, corpus_embeddings):
    """P4：自适应投票机制实验"""
    logger.info("=" * 80)
    logger.info("P4：自适应投票机制实验")
    logger.info("=" * 80)

    dimension = model.get_model_info()["dimension"]
    seed_size = 3000
    target_prec = 0.35
    search_k = 300
    vote_k = 10

    # 用随机种子构建基础pipeline
    seed_df = select_seed_samples(train_df, seed_size)
    seed_texts = seed_df["text"].tolist()
    seed_labels_arr = seed_df["labels"].values
    logger.info(f"  编码种子 ({len(seed_texts)} 条)...")
    seed_embeddings = model.encode(seed_texts, batch_size=64, show_progress=True)

    corpus_labels = train_df["labels"].values
    corpus_index = FaissIndexManager(dimension=dimension)
    corpus_index.build_index(corpus_embeddings)
    search_fn = lambda query, top_k: corpus_index.search(query, top_k=top_k, n_probe=50)

    seed_index = FaissIndexManager(dimension=dimension)
    seed_index.build_index(seed_embeddings)

    optimizer = SeedThresholdOptimizerV2(
        target_precision=target_prec, search_k=search_k,
        min_correct=3, fallback_strategy="percentile"
    )
    seed_thresholds = optimizer.optimize_all_seeds(
        seed_embeddings=seed_embeddings, seed_labels=seed_labels_arr,
        index_search_fn=search_fn, corpus_labels=corpus_labels,
        show_progress=True
    )

    registry = SeedThresholdRegistry()
    for idx, result in seed_thresholds.items():
        registry.register(seed_index=idx, label=int(seed_labels_arr[idx]),
                          threshold=result['threshold'], precision=result['precision'],
                          recall_k=result.get('recall_k', 0),
                          search_history=result.get('search_history', []))

    # 不同投票策略
    voting_strategies = {
        "standard": lambda: predict_multi_seed_voting(
            test_embeddings, seed_index, seed_labels_arr, registry, top_k_seeds=vote_k),
        "confidence_weighted": lambda: predict_confidence_weighted(
            test_embeddings, seed_index, seed_labels_arr, registry, top_k_seeds=vote_k),
        "adaptive_vote_k": lambda: predict_adaptive_vote_k(
            test_embeddings, seed_index, seed_labels_arr, registry, max_k=20),
        "threshold_relaxation_0.9": lambda: predict_threshold_relaxation(
            test_embeddings, seed_index, seed_labels_arr, registry, top_k_seeds=vote_k, relax_ratio=0.9),
        "threshold_relaxation_0.85": lambda: predict_threshold_relaxation(
            test_embeddings, seed_index, seed_labels_arr, registry, top_k_seeds=vote_k, relax_ratio=0.85),
    }

    # 也测试不同vote_k的标准投票
    for vk in [5, 10, 15, 20]:
        voting_strategies[f"standard_k{vk}"] = (
            lambda vk=vk: predict_multi_seed_voting(
                test_embeddings, seed_index, seed_labels_arr, registry, top_k_seeds=vk)
        )

    results = []
    for name, fn in voting_strategies.items():
        logger.info(f"\n--- P4: {name} ---")
        predictions = fn()
        metrics = evaluate(predictions, test_labels)
        result = {'strategy': name, **metrics}
        results.append(result)
        logger.info(f"  覆盖率={metrics['coverage']:.4f}, 准确率={metrics['accuracy']:.4f}, F1={metrics['f1']:.4f}")

    return results, {
        'seed_index': seed_index,
        'seed_labels': seed_labels_arr,
        'registry': registry
    }


# ============================================================
# P5：增量种子补充
# ============================================================

def run_p5(model, train_df, test_embeddings, test_labels, corpus_embeddings):
    """P5：增量种子补充 - 对低覆盖率类别增加种子"""
    logger.info("=" * 80)
    logger.info("P5：增量种子补充实验")
    logger.info("=" * 80)

    dimension = model.get_model_info()["dimension"]
    seed_size = 2000
    target_prec = 0.40
    search_k = 300
    vote_k = 10
    n_labels = train_df['labels'].nunique()

    # 基线：均匀随机
    seed_df = select_seed_samples(train_df, seed_size)
    base_result = build_pipeline(model, train_df, seed_df, test_embeddings, test_labels,
                                 target_precision=target_prec, search_k=search_k, vote_k=vote_k)

    # 分析per-label覆盖率
    per_label = evaluate_per_label(base_result['predictions'], test_labels, n_labels)
    logger.info("\n基线per-label覆盖率:")
    low_labels = []
    for label, info in sorted(per_label.items()):
        logger.info(f"  label {label}: cov={info['coverage']:.3f}, acc={info['accuracy']:.3f}, n={info['n_samples']}")
        if info['coverage'] < 0.80:
            low_labels.append(label)

    logger.info(f"\n低覆盖率(<80%)类别: {low_labels}")

    # 对低覆盖率类别增加种子
    results = [{'strategy': 'baseline_uniform', **base_result['vote']}]

    for boost_factor in [1.5, 2.0, 3.0]:
        logger.info(f"\n--- P5: boost_factor={boost_factor} ---")

        # 计算每个类别的种子数
        base_per_label = max(1, seed_size // n_labels)
        label_seed_counts = {label: base_per_label for label in train_df['labels'].unique()}
        for label in low_labels:
            label_seed_counts[label] = int(base_per_label * boost_factor)

        # 重新抽样
        seed_dfs = []
        for label in train_df['labels'].unique():
            label_df = train_df[train_df['labels'] == label]
            n = min(label_seed_counts[label], len(label_df))
            seed_dfs.append(label_df.sample(n=n, random_state=42))
        boosted_seed_df = pd.concat(seed_dfs, ignore_index=True)

        logger.info(f"  总种子数={len(boosted_seed_df)}")
        result = build_pipeline(model, train_df, boosted_seed_df, test_embeddings, test_labels,
                                target_precision=target_prec, search_k=search_k, vote_k=vote_k)

        # per-label分析
        per_label_boosted = evaluate_per_label(result['predictions'], test_labels, n_labels)

        results.append({
            'strategy': f'boost_{boost_factor}x',
            'seed_size_actual': len(boosted_seed_df),
            **result['vote'],
            'per_label': per_label_boosted
        })
        v = result['vote']
        logger.info(f"  覆盖率={v['coverage']:.4f}, 准确率={v['accuracy']:.4f}, F1={v['f1']:.4f}")

    return results


# ============================================================
# P6：全量测试集验证
# ============================================================

def run_p6(model, train_df, test_df, corpus_embeddings):
    """P6：全量测试集验证"""
    logger.info("=" * 80)
    logger.info("P6：全量测试集验证")
    logger.info("=" * 80)

    dimension = model.get_model_info()["dimension"]
    seed_size = 3000
    target_prec = 0.35
    search_k = 300
    vote_k = 10

    # 编码全量测试集
    test_texts = test_df["text"].tolist()
    test_labels_arr = test_df["labels"].values
    logger.info(f"编码全量测试集 ({len(test_texts)} 条)...")
    test_embeddings = model.encode(test_texts, batch_size=64, show_progress=True)

    # 最优配置
    seed_df = select_seed_samples(train_df, seed_size)
    result = build_pipeline(model, train_df, seed_df, test_embeddings, test_labels_arr,
                            target_precision=target_prec, search_k=search_k, vote_k=vote_k)

    n_labels = train_df['labels'].nunique()
    per_label = evaluate_per_label(result['predictions'], test_labels_arr, n_labels)

    full_results = {
        'test_set_size': len(test_texts),
        'vote': result['vote'],
        'threshold_stats': result['threshold_stats'],
        'per_label': per_label
    }

    logger.info(f"\n全量测试集结果:")
    v = result['vote']
    logger.info(f"  覆盖率={v['coverage']:.4f}, 准确率={v['accuracy']:.4f}, F1={v['f1']:.4f}")
    logger.info(f"  分类数={v['n_classified']}/{v['n_total']}")

    return full_results


# ============================================================
# 主函数
# ============================================================

def main():
    logger.info("=" * 100)
    logger.info("V5 优化实验：P1 + P2 + P4 + P5 + P6")
    logger.info("=" * 100)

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

    logger.info(f"数据集: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")

    # 使用bge-small-zh作为P1/P4/P5的基线模型
    model = ModelRegistry.create("bge-small-zh")
    dimension = model.get_model_info()["dimension"]

    corpus_texts = train_df["text"].tolist()
    corpus_labels = train_df["labels"].values
    logger.info(f"编码检索库 ({len(corpus_texts):,} 条)...")
    corpus_embeddings = model.encode(corpus_texts, batch_size=64, show_progress=True)

    # 测试集（P1/P4/P5用2000条子集，P6用全量）
    test_texts = test_df["text"].tolist()
    test_labels_arr = test_df["labels"].values
    test_sample_size = min(2000, len(test_texts))
    logger.info(f"编码测试子集 ({test_sample_size} 条)...")
    test_embeddings = model.encode(test_texts[:test_sample_size], batch_size=64, show_progress=True)
    test_labels_subset = test_labels_arr[:test_sample_size]

    all_results = {}

    # ---- P1 ----
    try:
        p1_results = run_p1(model, train_df, test_embeddings, test_labels_subset, corpus_embeddings)
        all_results['P1'] = [
            {
                'strategy': r['strategy'],
                'seed_size_actual': r['seed_size_actual'],
                'vote': r['vote'],
                'threshold_stats': r['threshold_stats']
            } for r in p1_results
        ]
    except Exception as e:
        logger.error(f"P1 failed: {e}")
        import traceback; traceback.print_exc()
        all_results['P1'] = str(e)

    # ---- P2 ----
    try:
        p2_results = run_p2(train_df, test_texts, test_labels_arr, test_sample_size)
        all_results['P2'] = [
            {
                'model_name': r['model_name'],
                'dimension': r['dimension'],
                'vote': r['vote'],
                'threshold_stats': r['threshold_stats']
            } for r in p2_results
        ]
    except Exception as e:
        logger.error(f"P2 failed: {e}")
        import traceback; traceback.print_exc()
        all_results['P2'] = str(e)

    # ---- P4 ----
    try:
        p4_results, p4_assets = run_p4(model, train_df, test_embeddings, test_labels_subset, corpus_embeddings)
        all_results['P4'] = p4_results
    except Exception as e:
        logger.error(f"P4 failed: {e}")
        import traceback; traceback.print_exc()
        all_results['P4'] = str(e)

    # ---- P5 ----
    try:
        p5_results = run_p5(model, train_df, test_embeddings, test_labels_subset, corpus_embeddings)
        all_results['P5'] = p5_results
    except Exception as e:
        logger.error(f"P5 failed: {e}")
        import traceback; traceback.print_exc()
        all_results['P5'] = str(e)

    # ---- P6 ----
    try:
        p6_results = run_p6(model, train_df, test_df, corpus_embeddings)
        all_results['P6'] = p6_results
    except Exception as e:
        logger.error(f"P6 failed: {e}")
        import traceback; traceback.print_exc()
        all_results['P6'] = str(e)

    # 保存
    output_path = Path("experiments/v5_optimization")
    output_path.mkdir(parents=True, exist_ok=True)
    with open(output_path / "results.json", 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)

    # 汇总
    logger.success("\n" + "=" * 100)
    logger.success("V5优化实验汇总")
    logger.success("=" * 100)

    # P1
    if isinstance(all_results.get('P1'), list):
        logger.success("\n--- P1 种子质量筛选 ---")
        logger.success(f"{'策略':<12} {'种子数':>6} {'覆盖率':>7} {'准确率':>7} {'F1':>7}")
        for r in all_results['P1']:
            v = r['vote']
            logger.success(f"{r['strategy']:<12} {r['seed_size_actual']:>6} {v['coverage']:>7.4f} {v['accuracy']:>7.4f} {v['f1']:>7.4f}")

    # P2
    if isinstance(all_results.get('P2'), list):
        logger.success("\n--- P2 更大嵌入模型 ---")
        logger.success(f"{'模型':<15} {'维度':>5} {'覆盖率':>7} {'准确率':>7} {'F1':>7}")
        for r in all_results['P2']:
            v = r['vote']
            logger.success(f"{r['model_name']:<15} {r['dimension']:>5} {v['coverage']:>7.4f} {v['accuracy']:>7.4f} {v['f1']:>7.4f}")

    # P4
    if isinstance(all_results.get('P4'), list):
        logger.success("\n--- P4 自适应投票机制 ---")
        logger.success(f"{'策略':<28} {'覆盖率':>7} {'准确率':>7} {'F1':>7}")
        for r in all_results['P4']:
            logger.success(f"{r['strategy']:<28} {r['coverage']:>7.4f} {r['accuracy']:>7.4f} {r['f1']:>7.4f}")

    # P5
    if isinstance(all_results.get('P5'), list):
        logger.success("\n--- P5 增量种子补充 ---")
        logger.success(f"{'策略':<18} {'种子数':>6} {'覆盖率':>7} {'准确率':>7} {'F1':>7}")
        for r in all_results['P5']:
            n = r.get('seed_size_actual', 2000)
            logger.success(f"{r['strategy']:<18} {n:>6} {r['coverage']:>7.4f} {r['accuracy']:>7.4f} {r['f1']:>7.4f}")

    # P6
    if isinstance(all_results.get('P6'), dict):
        r = all_results['P6']
        v = r['vote']
        logger.success(f"\n--- P6 全量测试集验证 ---")
        logger.success(f"  测试集大小: {r['test_set_size']}")
        logger.success(f"  覆盖率={v['coverage']:.4f}, 准确率={v['accuracy']:.4f}, F1={v['f1']:.4f}")

    logger.success(f"\n结果已保存到: {output_path / 'results.json'}")
    return all_results


if __name__ == "__main__":
    main()
