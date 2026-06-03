"""基于验证集的种子阈值优化器

核心思想：直接在验证集上优化每条种子的阈值，而非在检索库上间接估计。
当前V1/V2的问题：在corpus上计算precision来确定阈值，但预测时用的是seed index，
两者的分布不同，导致阈值过于保守。

算法：
1. 用种子索引对验证集做最近邻匹配，找到每条种子的"责任样本"
2. 对每条种子，根据其责任样本的标签正确性，在相似度维度上搜索最优阈值
3. 约束：precision >= target_precision 的前提下，最大化 recall（即通过的样本数）
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
from loguru import logger
from tqdm import tqdm


class ValidationBasedThresholdOptimizer:
    """基于验证集的种子阈值优化器

    与 SeedThresholdOptimizerV2 的关键区别：
    - V2 在 corpus 上检索 top-k，计算 precision@k 来确定阈值
    - 本优化器直接在验证集上，对每条种子找到其"责任样本"，然后搜索最优阈值
    """

    def __init__(
        self,
        target_precision: float = 0.70,
        min_samples: int = 3,
        min_threshold: float = 0.3,
        max_threshold: float = 0.99,
        threshold_step: float = 0.005,
    ):
        """初始化

        Args:
            target_precision: 目标准确率下界（每条种子在阈值以上的样本中，正确比例不低于此值）
            min_samples: 最少责任样本数（少于此数则使用回退策略）
            min_threshold: 最小相似度阈值
            max_threshold: 最大相似度阈值
            threshold_step: 阈值搜索步长
        """
        self.target_precision = target_precision
        self.min_samples = min_samples
        self.min_threshold = min_threshold
        self.max_threshold = max_threshold
        self.threshold_step = threshold_step

        logger.info(
            f"ValidationBasedThresholdOptimizer: target_precision={target_precision}, "
            f"min_samples={min_samples}, threshold_range=[{min_threshold}, {max_threshold}], "
            f"step={threshold_step}"
        )

    def optimize(
        self,
        seed_embeddings: np.ndarray,
        seed_labels: np.ndarray,
        val_embeddings: np.ndarray,
        val_labels: np.ndarray,
        seed_index_search_fn=None,
    ) -> Dict[int, Dict]:
        """为所有种子优化阈值

        Args:
            seed_embeddings: 种子嵌入矩阵, shape=(n_seeds, dim)
            seed_labels: 种子标签, shape=(n_seeds,)
            val_embeddings: 验证集嵌入, shape=(n_val, dim)
            val_labels: 验证集标签, shape=(n_val,)
            seed_index_search_fn: 可选的种子索引搜索函数 (query, top_k) -> (distances, indices)
                                 如果提供，用于将验证样本分配到种子；否则用暴力搜索

        Returns:
            seed_thresholds: {seed_index: {threshold, precision, recall, n_responsible, n_correct, n_total}}
        """
        n_seeds = len(seed_labels)
        n_val = len(val_labels)

        logger.info(f"Optimizing thresholds for {n_seeds} seeds on {n_val} validation samples")

        # Step 1: 将每个验证样本分配到其最近种子
        # 对每个验证样本，找到最近的种子，记录 (seed_idx, similarity)
        seed_responsibilities = {i: [] for i in range(n_seeds)}  # seed_idx -> [(sim, is_correct)]

        if seed_index_search_fn is not None:
            # 使用FAISS索引批量查询
            batch_size = 1000
            for start in tqdm(range(0, n_val, batch_size), desc="Assigning val samples to seeds"):
                end = min(start + batch_size, n_val)
                batch_embs = val_embeddings[start:end].astype('float32')
                dists, indices = seed_index_search_fn(batch_embs, top_k=1)

                for j in range(end - start):
                    val_idx = start + j
                    nearest_seed = int(indices[j, 0])
                    sim = float(dists[j, 0])
                    is_correct = int(val_labels[val_idx]) == int(seed_labels[nearest_seed])
                    seed_responsibilities[nearest_seed].append((sim, is_correct))
        else:
            # 暴力搜索：计算所有 val x seed 的相似度
            logger.info("Using brute-force search for seed assignment")
            # 归一化后用矩阵乘法计算余弦相似度
            seed_norm = seed_embeddings / (np.linalg.norm(seed_embeddings, axis=1, keepdims=True) + 1e-8)
            val_norm = val_embeddings / (np.linalg.norm(val_embeddings, axis=1, keepdims=True) + 1e-8)

            batch_size = 2000
            for start in tqdm(range(0, n_val, batch_size), desc="Assigning val samples to seeds"):
                end = min(start + batch_size, n_val)
                sim_matrix = np.dot(val_norm[start:end], seed_norm.T)  # (batch, n_seeds)
                nearest_seeds = np.argmax(sim_matrix, axis=1)
                max_sims = np.max(sim_matrix, axis=1)

                for j in range(end - start):
                    val_idx = start + j
                    nearest_seed = int(nearest_seeds[j])
                    sim = float(max_sims[j])
                    is_correct = int(val_labels[val_idx]) == int(seed_labels[nearest_seed])
                    seed_responsibilities[nearest_seed].append((sim, is_correct))

        # Step 2: 对每条种子，在其责任样本上搜索最优阈值
        seed_thresholds = {}
        for seed_idx in tqdm(range(n_seeds), desc="Optimizing per-seed thresholds"):
            samples = seed_responsibilities[seed_idx]

            if len(samples) < self.min_samples:
                # 责任样本太少，使用回退策略
                result = self._fallback_threshold(samples)
            else:
                result = self._optimize_single_seed(samples, int(seed_labels[seed_idx]))

            seed_thresholds[seed_idx] = result

        # 统计
        thresholds = [r['threshold'] for r in seed_thresholds.values()]
        precisions = [r['precision'] for r in seed_thresholds.values()]
        recalls = [r['recall'] for r in seed_thresholds.values()]

        logger.success(
            f"Validation-based optimization complete: "
            f"threshold_mean={np.mean(thresholds):.4f}, std={np.std(thresholds):.4f}, "
            f"precision_mean={np.mean(precisions):.3f}, recall_mean={np.mean(recalls):.3f}"
        )

        return seed_thresholds

    def _optimize_single_seed(self, samples: List[Tuple[float, bool]], seed_label: int) -> Dict:
        """为单条种子优化阈值

        在满足 precision >= target_precision 的约束下，最大化 recall（通过的样本数）。

        Args:
            samples: [(similarity, is_correct), ...] 按相似度降序排列
            seed_label: 种子标签

        Returns:
            {threshold, precision, recall, n_responsible, n_correct, n_total}
        """
        # 按相似度降序排列
        samples_sorted = sorted(samples, key=lambda x: -x[0])

        n_total = len(samples_sorted)
        n_correct_total = sum(1 for _, is_correct in samples_sorted if is_correct)

        # 在不同阈值下计算 precision 和 recall
        # 阈值 = 某个样本的相似度，高于此阈值的样本都被接受
        best_threshold = self.max_threshold
        best_precision = 1.0
        best_recall = 0.0
        best_n_pass = 0

        # 尝试不同的阈值：从高到低扫描
        # 对于每个可能的阈值（取每个样本的相似度作为候选阈值），
        # 计算高于此阈值的样本的 precision 和 recall
        unique_sims = sorted(set(s for s, _ in samples_sorted), reverse=True)

        for threshold in unique_sims:
            if threshold < self.min_threshold:
                break
            if threshold > self.max_threshold:
                continue

            # 高于此阈值的样本
            pass_mask = [s >= threshold for s, _ in samples_sorted]
            n_pass = sum(pass_mask)
            if n_pass == 0:
                continue

            n_correct_pass = sum(
                1 for (s, is_correct), passed in zip(samples_sorted, pass_mask)
                if passed and is_correct
            )

            precision = n_correct_pass / n_pass
            recall = n_correct_pass / max(n_correct_total, 1)

            if precision >= self.target_precision:
                # 满足精度约束，选择通过样本最多的阈值
                if n_pass > best_n_pass:
                    best_threshold = threshold
                    best_precision = precision
                    best_recall = recall
                    best_n_pass = n_pass

        # 如果没有任何阈值满足精度约束，使用最保守的阈值
        if best_n_pass == 0 and n_total > 0:
            # 找到最高相似度的正确样本
            correct_sims = [s for s, is_correct in samples_sorted if is_correct]
            if correct_sims:
                best_threshold = max(correct_sims)
                best_precision = 1.0
                best_recall = 1.0 / max(n_correct_total, 1)
                best_n_pass = 1
            else:
                best_threshold = self.max_threshold
                best_precision = 1.0
                best_recall = 0.0
                best_n_pass = 0

        return {
            'threshold': float(best_threshold),
            'precision': float(best_precision),
            'recall': float(best_recall),
            'n_responsible': int(n_total),
            'n_correct': int(n_correct_total),
            'n_pass': int(best_n_pass),
            'method': 'validation_scan',
        }

    def _fallback_threshold(self, samples: List[Tuple[float, bool]]) -> Dict:
        """回退策略：责任样本太少时"""
        correct_sims = [s for s, is_correct in samples if is_correct]

        if correct_sims:
            # 使用最低正确样本的相似度作为阈值（保守）
            threshold = min(correct_sims)
            threshold = max(self.min_threshold, min(self.max_threshold, threshold))
        else:
            threshold = self.max_threshold

        return {
            'threshold': float(threshold),
            'precision': 1.0,
            'recall': 0.0,
            'n_responsible': len(samples),
            'n_correct': len(correct_sims),
            'n_pass': len(correct_sims),
            'method': 'fallback',
        }

    def get_optimizer_info(self) -> Dict:
        """获取优化器信息"""
        return {
            'target_precision': self.target_precision,
            'min_samples': self.min_samples,
            'threshold_range': [self.min_threshold, self.max_threshold],
            'threshold_step': self.threshold_step,
        }
