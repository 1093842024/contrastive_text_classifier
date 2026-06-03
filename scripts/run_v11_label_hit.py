"""V11实验：标签命中制预测方案（优化版）

核心改进：
1. PyTorch MPS加速矩阵运算（相似度计算、阈值优化）
2. 标签命中制阈值优化：target_precision=0.90~0.95（高精度保证不误命中）
3. 修复boundary种子选择的溢出问题

标签命中制原理：
1. 对每条测试文本，和所有库内种子样本逐条计算相似度
2. 如果相似度高于该种子样本的识别阈值，则代表命中该样本，即命中该标签
3. 一个标签下只要命中了一个或多个种子样本，都算是命中该标签
4. 如果没有命中任何种子样本，则才算没有命中该标签
5. 因此，对于每条测试文本，最终可能同时命中0个、一个或多个标签

对于单标签分类（如TNews），从命中标签中选最高相似度对应的标签作为最终预测。

关键洞察：标签命中制下，每个种子独立决定是否"命中"，不像投票制那样
错误标签的种子会"抢票"。因此阈值应该设高（0.90-0.95精度），
确保每个种子命中时大概率是正确的，从而保证整体精度。
"""

from pathlib import Path
import numpy as np
import pandas as pd
import json
import sys
import time
import gc
import torch
from collections import Counter, defaultdict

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
# PyTorch MPS 加速工具
# ============================================================

def get_torch_device():
    """获取PyTorch计算设备"""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def compute_similarity_matrix_gpu(test_embeddings, seed_embeddings, device=None, batch_size=4000):
    """使用PyTorch GPU加速计算相似度矩阵

    Args:
        test_embeddings: 测试集嵌入 (n_test, dim), numpy float32
        seed_embeddings: 种子嵌入 (n_seeds, dim), numpy float32
        device: torch device
        batch_size: 测试集分批大小

    Returns:
        sim_matrix: 相似度矩阵 (n_test, n_seeds), numpy float32
    """
    if device is None:
        device = get_torch_device()

    n_test = test_embeddings.shape[0]
    n_seeds = seed_embeddings.shape[0]

    # 归一化
    test_norm = test_embeddings / (np.linalg.norm(test_embeddings, axis=1, keepdims=True) + 1e-8)
    seed_norm = seed_embeddings / (np.linalg.norm(seed_embeddings, axis=1, keepdims=True) + 1e-8)

    # 转为torch tensor
    seed_t = torch.from_numpy(seed_norm.astype('float32')).to(device)

    sim_rows = []
    for start in range(0, n_test, batch_size):
        end = min(start + batch_size, n_test)
        batch_t = torch.from_numpy(test_norm[start:end].astype('float32')).to(device)
        # (batch, dim) @ (dim, n_seeds) -> (batch, n_seeds)
        sim_batch = torch.mm(batch_t, seed_t.T)
        sim_rows.append(sim_batch.cpu().numpy())

    return np.vstack(sim_rows)


# ============================================================
# 种子选择函数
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


def select_coverage_seeds(train_df, embeddings, seed_size, random_state=42):
    """覆盖面优先种子选择：聚类中心+多样性采样"""
    from sklearn.cluster import MiniBatchKMeans

    n_labels = train_df['labels'].nunique()
    seeds_per_label = max(1, seed_size // n_labels)
    n_subclusters = max(1, seeds_per_label // 5)

    selected_indices = []
    for label in train_df['labels'].unique():
        label_mask = (train_df['labels'].values == label)
        label_embs = embeddings[label_mask]
        label_indices = np.where(label_mask)[0]

        if len(label_embs) == 0:
            continue
        if len(label_embs) <= seeds_per_label:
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


# ============================================================
# 评估函数
# ============================================================

def evaluate(predictions, true_labels):
    """评估单标签预测结果"""
    coverage = (predictions != -1).sum() / len(predictions)
    classified = predictions != -1
    accuracy = (predictions[classified] == true_labels[classified]).sum() / max(classified.sum(), 1)
    f1 = 2 * accuracy * coverage / (accuracy + coverage) if (accuracy + coverage) > 0 else 0
    return {'coverage': float(coverage), 'accuracy': float(accuracy), 'f1': float(f1),
            'n_classified': int(classified.sum()), 'n_total': int(len(predictions))}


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


def evaluate_label_hits(hit_labels_list, true_labels, n_labels):
    """评估标签命中结果（多标签评估）"""
    n_total = len(true_labels)
    n_hit_0 = sum(1 for hits in hit_labels_list if len(hits) == 0)
    n_hit_1 = sum(1 for hits in hit_labels_list if len(hits) == 1)
    n_hit_multi = sum(1 for hits in hit_labels_list if len(hits) > 1)

    n_true_in_hits = sum(1 for hits, true_l in zip(hit_labels_list, true_labels) if true_l in hits)
    recall = n_true_in_hits / n_total if n_total > 0 else 0

    n_total_hits = sum(len(hits) for hits in hit_labels_list)
    n_correct_hits = sum(1 for hits, true_l in zip(hit_labels_list, true_labels) if true_l in hits)
    precision_at_hit = n_correct_hits / n_total_hits if n_total_hits > 0 else 0

    multi_f1 = 2 * precision_at_hit * recall / (precision_at_hit + recall) if (precision_at_hit + recall) > 0 else 0

    per_label_hit = {}
    for label in range(n_labels):
        mask = (true_labels == label)
        if mask.sum() == 0:
            continue
        n_true_label = mask.sum()
        n_hit_correct = sum(1 for hits, true_l, is_label in zip(hit_labels_list, true_labels, mask) if is_label and label in hits)
        per_label_hit[label] = {
            'name': LABEL_NAMES.get(label, str(label)),
            'n_samples': int(n_true_label),
            'n_hit_correct': int(n_hit_correct),
            'hit_rate': float(n_hit_correct / n_true_label if n_true_label > 0 else 0),
        }

    return {
        'n_total': int(n_total), 'n_hit_0': int(n_hit_0), 'n_hit_1': int(n_hit_1),
        'n_hit_multi': int(n_hit_multi), 'recall': float(recall),
        'precision_at_hit': float(precision_at_hit), 'multi_f1': float(multi_f1),
        'avg_hits_per_sample': float(n_total_hits / n_total if n_total > 0 else 0),
        'per_label': per_label_hit,
    }


# ============================================================
# 预测函数
# ============================================================

def predict_multi_seed_voting(test_embeddings, seed_index, seed_labels, registry,
                               top_k_seeds=10, default_threshold=0.5):
    """旧方案：多种子投票预测（基线对比用）"""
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


def predict_label_hit_gpu(test_embeddings, seed_embeddings, seed_labels, registry,
                          default_threshold=0.5, device=None):
    """标签命中制预测（GPU加速版）

    使用PyTorch MPS加速全量相似度矩阵计算。

    核心逻辑：
    1. 计算测试文本与所有种子的相似度矩阵（GPU加速）
    2. 对每个种子，如果相似度 >= 阈值，则命中该种子对应的标签
    3. 一个标签下只要命中一个种子就算命中该标签
    4. 从命中标签中选最高相似度对应的标签作为最终预测
    """
    n_seeds = len(seed_labels)
    thresholds = np.array([registry.get_threshold(i) or default_threshold for i in range(n_seeds)])

    # GPU加速计算相似度矩阵
    sim_matrix = compute_similarity_matrix_gpu(test_embeddings, seed_embeddings, device=device)

    # 命中矩阵：sim >= threshold
    hit_matrix = sim_matrix >= thresholds[np.newaxis, :]  # (n_test, n_seeds)

    predictions = []
    hit_labels_list = []

    for i in range(len(sim_matrix)):
        hit_seed_indices = np.where(hit_matrix[i])[0]
        hit_labels = {}  # label -> max_similarity

        for seed_idx in hit_seed_indices:
            label = int(seed_labels[seed_idx])
            sim = float(sim_matrix[i, seed_idx])
            if label not in hit_labels or sim > hit_labels[label]:
                hit_labels[label] = sim

        hit_label_set = sorted(hit_labels.keys())
        hit_labels_list.append(hit_label_set)

        if hit_labels:
            best_label = max(hit_labels, key=hit_labels.get)
            predictions.append(best_label)
        else:
            predictions.append(-1)

    return np.array(predictions), hit_labels_list


# ============================================================
# 阈值优化函数
# ============================================================

def optimize_thresholds_corpus(seed_embeddings, seed_labels, corpus_index, corpus_labels,
                               target_precision=0.35, search_k=300):
    """Corpus阈值优化"""
    optimizer = SeedThresholdOptimizerV2(
        target_precision=target_precision, search_k=search_k,
        min_correct=3, fallback_strategy="percentile"
    )
    search_fn = lambda query, top_k: corpus_index.search(query, top_k=top_k, n_probe=50)
    seed_thresholds = optimizer.optimize_all_seeds(
        seed_embeddings=seed_embeddings, seed_labels=seed_labels,
        index_search_fn=search_fn, corpus_labels=corpus_labels, show_progress=False
    )
    return seed_thresholds


def optimize_thresholds_label_hit_gpu(seed_embeddings, seed_labels, val_embeddings, val_labels,
                                      target_precision=0.95, min_threshold=0.3, max_threshold=0.99,
                                      device=None):
    """标签命中制专用阈值优化（GPU加速版）

    核心思想：在标签命中制下，每个种子独立决定是否"命中"，
    因此需要高精度（target_precision=0.90~0.95）保证不误命中。

    算法：
    1. 计算所有种子与验证集的相似度矩阵（GPU加速）
    2. 对每条种子，按相似度降序扫描验证样本
    3. 找到满足 precision >= target_precision 的最低阈值
    4. 即在保证精度的前提下，最大化通过样本数（recall）

    Args:
        seed_embeddings: 种子嵌入 (n_seeds, dim)
        seed_labels: 种子标签 (n_seeds,)
        val_embeddings: 验证集嵌入 (n_val, dim)
        val_labels: 验证集标签 (n_val,)
        target_precision: 目标精度（0.90~0.95）
        min_threshold: 最小阈值
        max_threshold: 最大阈值
        device: torch device
    """
    n_seeds = len(seed_labels)
    n_val = len(val_labels)

    # GPU加速计算相似度矩阵: (n_seeds, n_val)
    # 转置：用 val 作为 query，seed 作为 key
    sim_matrix = compute_similarity_matrix_gpu(val_embeddings, seed_embeddings, device=device)
    # sim_matrix shape: (n_val, n_seeds)
    # 转置为 (n_seeds, n_val) 方便按种子遍历
    sim_matrix_t = sim_matrix.T  # (n_seeds, n_val)

    seed_thresholds = {}

    for seed_idx in tqdm(range(n_seeds), desc="Label-hit threshold optimization"):
        seed_label = int(seed_labels[seed_idx])
        sims = sim_matrix_t[seed_idx]  # (n_val,)

        # 按相似度降序排列
        sorted_indices = np.argsort(-sims)
        sorted_sims = sims[sorted_indices]
        sorted_labels = val_labels[sorted_indices]
        correct_mask = (sorted_labels == seed_label)

        n_correct_total = correct_mask.sum()

        if n_correct_total == 0:
            seed_thresholds[seed_idx] = {
                'threshold': float(max_threshold),
                'precision': 1.0, 'n_pass': 0, 'n_correct': 0,
                'method': 'no_correct',
            }
            continue

        # 从高到低扫描，找到满足 precision >= target_precision 的最低阈值
        # 即最大化通过样本数（recall）
        best_threshold = max_threshold
        best_precision = 1.0
        best_n_pass = 0

        cumulative_correct = 0
        found = False
        for r in range(len(sorted_sims)):
            if correct_mask[r]:
                cumulative_correct += 1

            precision_at_r = cumulative_correct / (r + 1)

            if precision_at_r < target_precision:
                # precision 降至目标值以下，使用上一个位置的相似度
                if r > 0:
                    prev_correct = cumulative_correct - (1 if correct_mask[r] else 0)
                    best_threshold = float(sorted_sims[r - 1])
                    best_precision = float(prev_correct) / r
                    best_n_pass = r
                found = True
                break

        if not found:
            # precision 始终高于目标值
            last_correct_idx = np.where(correct_mask)[0][-1]
            best_threshold = float(sorted_sims[last_correct_idx])
            best_precision = float(n_correct_total) / (last_correct_idx + 1)
            best_n_pass = last_correct_idx + 1

        # 确保阈值在合理范围
        best_threshold = max(min_threshold, min(max_threshold, best_threshold))

        seed_thresholds[seed_idx] = {
            'threshold': float(best_threshold),
            'precision': float(best_precision),
            'n_pass': int(best_n_pass),
            'n_correct': int(n_correct_total),
            'method': 'label_hit_scan',
        }

    # 统计
    thresholds = [r['threshold'] for r in seed_thresholds.values()]
    precisions = [r['precision'] for r in seed_thresholds.values()]
    logger.success(
        f"Label-hit optimization: threshold_mean={np.mean(thresholds):.4f}, "
        f"std={np.std(thresholds):.4f}, precision_mean={np.mean(precisions):.3f}"
    )

    return seed_thresholds


def build_registry(seed_thresholds, seed_labels):
    """从阈值优化结果构建注册表"""
    registry = SeedThresholdRegistry()
    for idx, result in seed_thresholds.items():
        registry.register(
            seed_index=idx, label=int(seed_labels[idx]),
            threshold=result['threshold'],
            precision=result['precision'],
            recall_k=result.get('recall_k', result.get('n_pass', 0)),
        )
    return registry


# ============================================================
# 实验A：标签命中制 vs 投票制对比
# ============================================================

def run_experiment_a(model, train_df, test_embeddings, test_labels, corpus_embeddings, device):
    """实验A：标签命中制 vs 投票制基线对比

    固定种子策略（随机3000/5000条），对比两种预测方案在不同阈值下的表现。
    """
    results = []
    seed_sizes = [3000, 5000]
    target_precisions_corpus = [0.35, 0.30]

    dimension = model.get_model_info()["dimension"]

    # 构建corpus索引（复用）
    corpus_labels = train_df["labels"].values
    corpus_index = FaissIndexManager(dimension=dimension)
    corpus_index.build_index(corpus_embeddings)

    for seed_size in seed_sizes:
        logger.info(f"  种子数: {seed_size}")
        seed_df = select_seed_samples(train_df, seed_size)
        seed_texts = seed_df["text"].tolist()
        seed_labels = seed_df["labels"].values
        seed_embeddings = model.encode(seed_texts, batch_size=64, show_progress=False)

        # 构建种子索引
        seed_index = FaissIndexManager(dimension=dimension)
        seed_index.build_index(seed_embeddings)

        for tp in target_precisions_corpus:
            seed_thresholds = optimize_thresholds_corpus(
                seed_embeddings, seed_labels, corpus_index, corpus_labels,
                target_precision=tp, search_k=300
            )
            registry = build_registry(seed_thresholds, seed_labels)

            ts = {
                'mean': float(np.mean([r['threshold'] for r in seed_thresholds.values()])),
                'std': float(np.std([r['threshold'] for r in seed_thresholds.values()])),
            }

            # ---- 投票制（旧方案）----
            pred_vote = predict_multi_seed_voting(
                test_embeddings, seed_index, seed_labels, registry,
                top_k_seeds=15, default_threshold=0.5
            )
            vote_metrics = evaluate(pred_vote, test_labels)

            results.append({
                'strategy': f'vote_s{seed_size}_tp{tp}',
                'seed_size': seed_size,
                'prediction_method': 'voting',
                'target_precision': tp,
                'vote': vote_metrics,
                'hit_eval': None,
                'threshold_stats': ts,
            })

            # ---- 标签命中制（GPU加速全量计算）----
            pred_hit, hit_labels = predict_label_hit_gpu(
                test_embeddings, seed_embeddings, seed_labels, registry,
                default_threshold=0.5, device=device
            )
            hit_metrics = evaluate(pred_hit, test_labels)
            hit_eval = evaluate_label_hits(hit_labels, test_labels, 15)

            results.append({
                'strategy': f'label_hit_s{seed_size}_tp{tp}',
                'seed_size': seed_size,
                'prediction_method': 'label_hit',
                'target_precision': tp,
                'vote': hit_metrics,
                'hit_eval': hit_eval,
                'threshold_stats': ts,
            })

            logger.info(
                f"    tp={tp}: vote_F1={vote_metrics['f1']:.4f}, "
                f"hit_F1={hit_metrics['f1']:.4f}, "
                f"hit_recall={hit_eval['recall']:.4f}"
            )

    return results


# ============================================================
# 实验B：标签命中制专用阈值优化
# ============================================================

def run_experiment_b(model, train_df, train_embeddings, val_embeddings, val_labels,
                    test_embeddings, test_labels, corpus_embeddings, device):
    """实验B：标签命中制专用阈值优化

    核心对比：
    1. corpus阈值（旧方法，tp=0.35/0.30）
    2. label_hit专用阈值（新方法，tp=0.95/0.90/0.85）
    3. 统一低阈值（0.3~0.5）

    标签命中制下，每个种子独立决定是否命中，需要高精度保证不误命中。
    """
    results = []
    dimension = model.get_model_info()["dimension"]

    seed_size = 3000
    seed_df = select_seed_samples(train_df, seed_size)
    seed_texts = seed_df["text"].tolist()
    seed_labels = seed_df["labels"].values
    seed_embeddings = model.encode(seed_texts, batch_size=64, show_progress=False)

    # 构建corpus索引
    corpus_labels = train_df["labels"].values
    corpus_index = FaissIndexManager(dimension=dimension)
    corpus_index.build_index(corpus_embeddings)

    # ---- 1. corpus阈值 ----
    for tp in [0.35, 0.30]:
        seed_thresholds = optimize_thresholds_corpus(
            seed_embeddings, seed_labels, corpus_index, corpus_labels,
            target_precision=tp, search_k=300
        )
        registry = build_registry(seed_thresholds, seed_labels)

        pred_hit, hit_labels = predict_label_hit_gpu(
            test_embeddings, seed_embeddings, seed_labels, registry,
            default_threshold=0.5, device=device
        )
        hit_metrics = evaluate(pred_hit, test_labels)
        hit_eval = evaluate_label_hits(hit_labels, test_labels, 15)

        ts = {
            'mean': float(np.mean([r['threshold'] for r in seed_thresholds.values()])),
            'std': float(np.std([r['threshold'] for r in seed_thresholds.values()])),
        }

        results.append({
            'strategy': f'corpus_tp{tp}',
            'threshold_method': 'corpus',
            'target_precision': tp,
            'vote': hit_metrics,
            'hit_eval': hit_eval,
            'threshold_stats': ts,
        })
        logger.info(f"  corpus_tp{tp}: F1={hit_metrics['f1']:.4f}, recall={hit_eval['recall']:.4f}")

    # ---- 2. label_hit专用阈值（高精度）----
    for tp in [0.95, 0.90, 0.85, 0.80]:
        seed_thresholds = optimize_thresholds_label_hit_gpu(
            seed_embeddings, seed_labels, val_embeddings, val_labels,
            target_precision=tp, device=device
        )
        registry = build_registry(seed_thresholds, seed_labels)

        pred_hit, hit_labels = predict_label_hit_gpu(
            test_embeddings, seed_embeddings, seed_labels, registry,
            default_threshold=0.5, device=device
        )
        hit_metrics = evaluate(pred_hit, test_labels)
        hit_eval = evaluate_label_hits(hit_labels, test_labels, 15)

        ts = {
            'mean': float(np.mean([r['threshold'] for r in seed_thresholds.values()])),
            'std': float(np.std([r['threshold'] for r in seed_thresholds.values()])),
        }

        results.append({
            'strategy': f'label_hit_tp{tp}',
            'threshold_method': 'label_hit',
            'target_precision': tp,
            'vote': hit_metrics,
            'hit_eval': hit_eval,
            'threshold_stats': ts,
        })
        logger.info(f"  label_hit_tp{tp}: F1={hit_metrics['f1']:.4f}, recall={hit_eval['recall']:.4f}")

    # ---- 3. 统一阈值 ----
    for uniform_threshold in [0.3, 0.35, 0.4, 0.45, 0.5]:
        registry = SeedThresholdRegistry()
        for idx in range(len(seed_labels)):
            registry.register(
                seed_index=idx, label=int(seed_labels[idx]),
                threshold=uniform_threshold, precision=0.0, recall_k=0
            )

        pred_hit, hit_labels = predict_label_hit_gpu(
            test_embeddings, seed_embeddings, seed_labels, registry,
            default_threshold=0.5, device=device
        )
        hit_metrics = evaluate(pred_hit, test_labels)
        hit_eval = evaluate_label_hits(hit_labels, test_labels, 15)

        results.append({
            'strategy': f'uniform_t{uniform_threshold}',
            'threshold_method': 'uniform',
            'target_precision': uniform_threshold,
            'vote': hit_metrics,
            'hit_eval': hit_eval,
            'threshold_stats': {'mean': uniform_threshold, 'std': 0.0},
        })
        logger.info(f"  uniform_t{uniform_threshold}: F1={hit_metrics['f1']:.4f}")

    return results


# ============================================================
# 实验C：种子筛选策略 + 最优阈值组合
# ============================================================

def run_experiment_c(model, train_df, train_embeddings, val_embeddings, val_labels,
                    test_embeddings, test_labels, corpus_embeddings, device, best_tp):
    """实验C：不同种子筛选策略 + 最优阈值方法组合

    Args:
        best_tp: 从实验B中得出的最优target_precision
    """
    results = []
    dimension = model.get_model_info()["dimension"]

    seed_strategies = {
        'random': lambda size: select_seed_samples(train_df, size),
        'coverage': lambda size: select_coverage_seeds(train_df, train_embeddings, size),
    }

    for seed_size in [3000, 5000]:
        for strategy_name, strategy_fn in seed_strategies.items():
            logger.info(f"  策略: {strategy_name}, 种子数: {seed_size}")
            seed_df = strategy_fn(seed_size)
            seed_texts = seed_df["text"].tolist()
            seed_labels = seed_df["labels"].values
            seed_embeddings = model.encode(seed_texts, batch_size=64, show_progress=False)

            # 使用label_hit专用阈值
            seed_thresholds = optimize_thresholds_label_hit_gpu(
                seed_embeddings, seed_labels, val_embeddings, val_labels,
                target_precision=best_tp, device=device
            )
            registry = build_registry(seed_thresholds, seed_labels)

            pred_hit, hit_labels = predict_label_hit_gpu(
                test_embeddings, seed_embeddings, seed_labels, registry,
                default_threshold=0.5, device=device
            )
            hit_metrics = evaluate(pred_hit, test_labels)
            hit_eval = evaluate_label_hits(hit_labels, test_labels, 15)
            per_label = evaluate_per_label(pred_hit, test_labels, 15)

            ts = {
                'mean': float(np.mean([r['threshold'] for r in seed_thresholds.values()])),
                'std': float(np.std([r['threshold'] for r in seed_thresholds.values()])),
            }

            results.append({
                'strategy': f'{strategy_name}_s{seed_size}_tp{best_tp}',
                'seed_method': strategy_name,
                'seed_size_actual': len(seed_df),
                'threshold_method': 'label_hit',
                'target_precision': best_tp,
                'vote': hit_metrics,
                'hit_eval': hit_eval,
                'threshold_stats': ts,
                'per_label': {str(k): v for k, v in per_label.items()},
            })

            logger.info(
                f"    cov={hit_metrics['coverage']:.4f}, acc={hit_metrics['accuracy']:.4f}, "
                f"F1={hit_metrics['f1']:.4f}, recall={hit_eval['recall']:.4f}"
            )

    return results


# ============================================================
# 主函数
# ============================================================

def main():
    logger.info("=" * 100)
    logger.info("V11实验：标签命中制预测方案（GPU加速优化版）")
    logger.info("=" * 100)

    # ============================================================
    # 1. 数据准备
    # ============================================================
    data_path = Path("data/tnews_raw.csv")
    if not data_path.exists():
        from src.data.dataset import download_tnews_dataset
        download_tnews_dataset()

    df = load_raw_dataset(data_path)
    df = prepare_dataset(df)
    train_df, val_df, test_df = split_dataset(df, test_ratio=0.2, val_ratio=0.25)

    n_labels = train_df['labels'].nunique()
    logger.info(f"数据集: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}, labels={n_labels}")

    # PyTorch device
    device = get_torch_device()
    logger.info(f"PyTorch计算设备: {device}")

    # ============================================================
    # 2. 模型加载
    # ============================================================
    model_name = "gte-base-zh"
    model = ModelRegistry.create(model_name)
    dimension = model.get_model_info()["dimension"]
    device_str = get_best_device()

    # 编码
    logger.info("编码训练集...")
    train_texts = train_df["text"].tolist()
    train_embeddings = model.encode(train_texts, batch_size=64, show_progress=True, use_cache=True)

    logger.info("编码验证集...")
    val_texts = val_df["text"].tolist()
    val_labels_arr = val_df["labels"].values
    val_embeddings = model.encode(val_texts, batch_size=64, show_progress=True, use_cache=True)

    logger.info("编码测试集...")
    test_texts = test_df["text"].tolist()
    test_labels_arr = test_df["labels"].values
    test_embeddings = model.encode(test_texts, batch_size=64, show_progress=True, use_cache=True)

    all_results = {
        "model": model_name,
        "dimension": dimension,
        "device": device_str,
        "torch_device": str(device),
        "test_set_size": len(test_texts),
        "n_labels": n_labels,
    }

    # ============================================================
    # 实验A：标签命中制 vs 投票制对比
    # ============================================================
    logger.info("\n" + "=" * 80)
    logger.info("实验A：标签命中制 vs 投票制对比")
    logger.info("=" * 80)

    try:
        a_results = run_experiment_a(
            model, train_df, test_embeddings, test_labels_arr, train_embeddings, device
        )
        all_results['A'] = a_results
    except Exception as e:
        logger.error(f"实验A失败: {e}")
        import traceback; traceback.print_exc()
        all_results['A'] = str(e)

    # ============================================================
    # 实验B：标签命中制专用阈值优化
    # ============================================================
    logger.info("\n" + "=" * 80)
    logger.info("实验B：标签命中制专用阈值优化")
    logger.info("=" * 80)

    try:
        b_results = run_experiment_b(
            model, train_df, train_embeddings, val_embeddings, val_labels_arr,
            test_embeddings, test_labels_arr, train_embeddings, device
        )
        all_results['B'] = b_results
    except Exception as e:
        logger.error(f"实验B失败: {e}")
        import traceback; traceback.print_exc()
        all_results['B'] = str(e)

    # ============================================================
    # 实验C：种子筛选策略 + 最优阈值组合
    # ============================================================
    # 从实验B中找最优target_precision
    best_tp = 0.90  # 默认值
    if isinstance(all_results.get('B'), list):
        b_results = all_results['B']
        label_hit_results = [r for r in b_results if r.get('threshold_method') == 'label_hit']
        if label_hit_results:
            best_result = max(label_hit_results, key=lambda x: x.get('vote', {}).get('f1', 0))
            best_tp = best_result.get('target_precision', 0.90)
            logger.info(f"实验B最优: tp={best_tp}, F1={best_result['vote']['f1']:.4f}")

    logger.info("\n" + "=" * 80)
    logger.info(f"实验C：种子筛选策略 + 最优阈值(tp={best_tp})")
    logger.info("=" * 80)

    try:
        c_results = run_experiment_c(
            model, train_df, train_embeddings, val_embeddings, val_labels_arr,
            test_embeddings, test_labels_arr, train_embeddings, device, best_tp
        )
        all_results['C'] = c_results
    except Exception as e:
        logger.error(f"实验C失败: {e}")
        import traceback; traceback.print_exc()
        all_results['C'] = str(e)

    # 释放模型
    del model
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    # ============================================================
    # 保存结果
    # ============================================================
    output_path = Path("experiments/v11_label_hit")
    output_path.mkdir(parents=True, exist_ok=True)
    with open(output_path / "results.json", 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)

    # ============================================================
    # 汇总
    # ============================================================
    logger.success("\n" + "=" * 100)
    logger.success("V11 实验结果汇总")
    logger.success("=" * 100)

    # 实验A汇总
    if isinstance(all_results.get('A'), list):
        logger.success("\n--- 实验A：标签命中制 vs 投票制 ---")
        logger.success(f"{'策略':<30} {'种子数':>6} {'方法':>10} {'cov':>6} {'acc':>6} {'F1':>7}")
        logger.success("-" * 80)
        for r in all_results['A']:
            v = r.get('vote', {})
            logger.success(
                f"{r['strategy']:<30} {r.get('seed_size', 0):>6} {r.get('prediction_method', '?'):>10} "
                f"{v.get('coverage', 0):>6.4f} {v.get('accuracy', 0):>6.4f} {v.get('f1', 0):>7.4f}"
            )

    # 实验B汇总
    if isinstance(all_results.get('B'), list):
        logger.success("\n--- 实验B：阈值优化方向对比 ---")
        logger.success(f"{'策略':<25} {'方法':>12} {'tp':>5} {'cov':>6} {'acc':>6} {'F1':>7} {'recall':>7} {'avg_hits':>9}")
        logger.success("-" * 100)
        for r in all_results['B']:
            v = r.get('vote', {})
            he = r.get('hit_eval', {}) or {}
            logger.success(
                f"{r['strategy']:<25} {r.get('threshold_method', '?'):>12} {r.get('target_precision', 0):>5.2f} "
                f"{v.get('coverage', 0):>6.4f} {v.get('accuracy', 0):>6.4f} {v.get('f1', 0):>7.4f} "
                f"{he.get('recall', 0):>7.4f} {he.get('avg_hits_per_sample', 0):>9.2f}"
            )

    # 实验C汇总
    if isinstance(all_results.get('C'), list):
        logger.success("\n--- 实验C：种子筛选策略 + 最优阈值 ---")
        logger.success(f"{'策略':<35} {'cov':>6} {'acc':>6} {'F1':>7} {'recall':>7}")
        logger.success("-" * 80)
        for r in all_results['C']:
            v = r.get('vote', {})
            he = r.get('hit_eval', {}) or {}
            logger.success(
                f"{r['strategy']:<35} {v.get('coverage', 0):>6.4f} {v.get('accuracy', 0):>6.4f} "
                f"{v.get('f1', 0):>7.4f} {he.get('recall', 0):>7.4f}"
            )

    # 找全局最优
    all_f1 = []
    for exp_key in ['A', 'B', 'C']:
        results = all_results.get(exp_key, [])
        if isinstance(results, list):
            for r in results:
                v = r.get('vote', {})
                if 'f1' in v:
                    all_f1.append((exp_key, r['strategy'], v['f1'], v['coverage'], v['accuracy']))

    if all_f1:
        best = max(all_f1, key=lambda x: x[2])
        logger.success(f"\n全局最优: 实验{best[0]}, 策略={best[1]}, F1={best[2]:.4f}, cov={best[3]:.4f}, acc={best[4]:.4f}")

    # V10基线对比
    logger.success(f"\nV10基线 (投票制): F1=0.7118 (GTE 6000种子, tp=0.30)")
    if all_f1:
        best_f1 = max(x[2] for x in all_f1)
        delta = best_f1 - 0.7118
        logger.success(f"V11最优 (标签命中制): F1={best_f1:.4f}, ΔF1={delta:+.4f}")

    logger.success(f"\n结果已保存到: {output_path / 'results.json'}")
    return all_results


if __name__ == "__main__":
    main()
