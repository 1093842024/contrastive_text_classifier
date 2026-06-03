"""种子样本阈值优化模块 v2

改进算法：precision-recall递减扫描法
1. 对每条种子样本检索 top-k（大k值）
2. 按相似度从高到低扫描
3. 在每个位置计算 precision = (# correct) / position
4. 找到 precision 降至目标值的位置
5. 使用该位置的相似度作为阈值
"""

from typing import Dict, List, Optional, Callable
import numpy as np
from loguru import logger
from tqdm import tqdm


class SeedThresholdOptimizerV2:
    """种子样本阈值优化器 v2
    
    使用precision-recall递减扫描法，避免在precision低于目标时
    直接回退到max_threshold的问题。
    """
    
    def __init__(
        self,
        target_precision: float = 0.80,
        search_k: int = 200,
        min_correct: int = 3,
        min_threshold: float = 0.3,
        max_threshold: float = 0.99,
        fallback_strategy: str = "percentile"
    ):
        """初始化
        
        Args:
            target_precision: 目标准确率（precision降至该值时确定阈值）
            search_k: 检索的k值（需要足够大以覆盖阈值范围）
            min_correct: 最少正确样本数（少于此数则使用回退策略）
            min_threshold: 最小相似度阈值
            max_threshold: 最大相似度阈值
            fallback_strategy: 回退策略 - "percentile"(同类样本相似度百分位) 或 "max"(使用max_threshold)
        """
        self.target_precision = target_precision
        self.search_k = search_k
        self.min_correct = min_correct
        self.min_threshold = min_threshold
        self.max_threshold = max_threshold
        self.fallback_strategy = fallback_strategy
        
        logger.info(
            f"SeedThresholdOptimizerV2: target_precision={target_precision}, "
            f"search_k={search_k}, min_correct={min_correct}, "
            f"fallback={fallback_strategy}"
        )
    
    def optimize_seed_threshold(
        self,
        seed_embedding: np.ndarray,
        seed_label: int,
        index_search_fn: Callable,
        corpus_labels: np.ndarray
    ) -> Dict:
        """为单条种子样本优化阈值
        
        算法：
        1. 检索 top-k 样本
        2. 按相似度从高到低，逐步计算 precision@r
        3. 找到 precision 降至 target_precision 的位置 r*
        4. 使用第 r* 个样本的相似度作为阈值
        """
        seed_embedding = seed_embedding.reshape(1, -1).astype('float32')
        
        # 检索 top-k
        distances, indices = index_search_fn(seed_embedding, self.search_k)
        distances = distances[0]
        indices = indices[0]
        
        # 获取召回样本的标签
        retrieved_labels = corpus_labels[indices]
        correct_mask = (retrieved_labels == seed_label)
        
        n_correct_total = correct_mask.sum()
        
        if n_correct_total < self.min_correct:
            # 正确样本太少，使用回退策略
            return self._fallback_threshold(distances, correct_mask, n_correct_total)
        
        # 按相似度从高到低扫描，计算 precision@r
        best_threshold = self.max_threshold
        best_precision = 1.0
        best_position = 1
        found = False
        
        cumulative_correct = 0
        for r in range(len(distances)):
            if correct_mask[r]:
                cumulative_correct += 1
            
            precision_at_r = cumulative_correct / (r + 1)
            
            if precision_at_r <= self.target_precision and r > 0:
                # precision 降至目标值，使用上一个位置的相似度
                best_threshold = float(distances[r - 1])
                best_precision = float(cumulative_correct - (1 if correct_mask[r] else 0)) / r
                best_position = r
                found = True
                break
        
        if not found:
            # precision 始终高于目标值，使用最后一个正确样本的相似度
            last_correct_idx = np.where(correct_mask)[0][-1]
            best_threshold = float(distances[last_correct_idx])
            best_precision = float(n_correct_total) / (last_correct_idx + 1)
            best_position = last_correct_idx + 1
        
        # 确保阈值在合理范围
        best_threshold = max(self.min_threshold, min(self.max_threshold, best_threshold))
        
        return {
            'threshold': float(best_threshold),
            'precision': float(best_precision),
            'recall_k': int(best_position),
            'n_correct': int(n_correct_total),
            'n_retrieved': int(len(distances)),
            'method': 'precision_scan'
        }
    
    def _fallback_threshold(self, distances, correct_mask, n_correct):
        """回退策略：当正确样本太少时"""
        if self.fallback_strategy == "percentile" and n_correct > 0:
            # 使用同类样本的相似度分布的某个百分位
            correct_similarities = distances[correct_mask]
            # 使用最低相似度作为阈值（保守）
            threshold = float(correct_similarities[-1]) if len(correct_similarities) > 0 else self.max_threshold
            precision = 1.0  # 只有正确样本在阈值之上
        else:
            threshold = self.max_threshold
            precision = 1.0
        
        threshold = max(self.min_threshold, min(self.max_threshold, threshold))
        
        return {
            'threshold': float(threshold),
            'precision': float(precision),
            'recall_k': 0,
            'n_correct': int(n_correct),
            'n_retrieved': int(len(distances)),
            'method': 'fallback'
        }
    
    def optimize_all_seeds(
        self,
        seed_embeddings: np.ndarray,
        seed_labels: np.ndarray,
        index_search_fn: Callable,
        corpus_labels: np.ndarray,
        show_progress: bool = True
    ) -> Dict[int, Dict]:
        """为所有种子样本优化阈值"""
        n_seeds = len(seed_labels)
        logger.info(f"Optimizing thresholds for {n_seeds} seed samples (v2)")
        
        seed_thresholds = {}
        iterator = tqdm(range(n_seeds), desc="Optimizing seed thresholds") if show_progress else range(n_seeds)
        
        for idx in iterator:
            result = self.optimize_seed_threshold(
                seed_embedding=seed_embeddings[idx],
                seed_label=seed_labels[idx],
                index_search_fn=index_search_fn,
                corpus_labels=corpus_labels
            )
            seed_thresholds[idx] = result
        
        # 统计
        thresholds = [r['threshold'] for r in seed_thresholds.values()]
        precisions = [r['precision'] for r in seed_thresholds.values()]
        methods = [r['method'] for r in seed_thresholds.values()]
        
        logger.success(
            f"All seeds optimized: "
            f"threshold_mean={np.mean(thresholds):.4f}, std={np.std(thresholds):.4f}, "
            f"precision_mean={np.mean(precisions):.3f}, "
            f"fallback_ratio={methods.count('fallback')/len(methods):.3f}"
        )
        
        return seed_thresholds
